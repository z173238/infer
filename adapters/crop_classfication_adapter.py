from __future__ import annotations

import inspect
import json
import logging
import os
import shutil
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Sequence

from ht_infer.config.loader import load_config
from ht_infer.io.manifest import load_manifest

if TYPE_CHECKING:
    from ht_infer.core.context import JobContext
    from ht_infer.core.metrics import StageMetrics


IMAGE_SUFFIXES = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".img", ".jp2"}
PROB_SUFFIX = "_prob.tif"


def _add_sys_path(path: Path) -> None:
    if path.exists():
        text = str(path)
        if text not in sys.path:
            sys.path.insert(0, text)


def ensure_workspace_dependencies() -> None:
    """Make sibling CropMapping/cztools checkouts importable when present."""
    this_file = Path(__file__).resolve()
    workspace_root = this_file.parents[2]

    candidates = [
        os.environ.get("CROPMAPPING_ROOT"),
        os.environ.get("CZTOOLS_ROOT"),
        str(workspace_root / "CropMapping"),
        str(workspace_root / "cztools"),
    ]
    for candidate in candidates:
        if candidate:
            _add_sys_path(Path(candidate))


def clear_image_files(directory: str | Path, suffixes: set[str] | None = None) -> None:
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    allowed = suffixes or IMAGE_SUFFIXES
    for path in root.iterdir():
        if path.is_file() and path.suffix.lower() in allowed:
            path.unlink()


def count_images(directory: str | Path, suffixes: set[str] | None = None) -> int:
    root = Path(directory)
    if not root.exists():
        return 0
    allowed = suffixes or IMAGE_SUFFIXES
    return sum(1 for path in root.iterdir() if path.is_file() and path.suffix.lower() in allowed)


def band_count(tif_path: str | Path) -> int:
    ensure_workspace_dependencies()
    try:
        from cztools import tif_tools as tt

        return int(tt.openImgFile(str(tif_path))[3])
    except Exception:
        import rasterio

        with rasterio.open(tif_path) as src:
            return int(src.count)


def split_image_auto(
    *,
    tif_path: str | Path,
    file_base_name: str,
    tiles_dir: str | Path,
    size: int,
    slide: int,
    filter_zero: bool,
    split_info_path: str | Path,
    save_channel: int | None,
) -> None:
    """按配置切分高分影像；兼容不支持 save_channel 的旧版 cztools。"""
    ensure_workspace_dependencies()
    from cztools import tif_tools as tt

    Path(tiles_dir).mkdir(parents=True, exist_ok=True)
    kwargs: Dict[str, Any] = {}
    if save_channel is not None:
        try:
            supports_save_channel = "save_channel" in inspect.signature(tt.split_image_auto).parameters
        except (TypeError, ValueError):
            supports_save_channel = False
        if supports_save_channel:
            kwargs["save_channel"] = int(save_channel)
        elif int(save_channel) != 3:
            raise RuntimeError(
                "Current cztools.tif_tools.split_image_auto does not support save_channel, "
                f"but tiling.input_channels={save_channel}. Upgrade cztools or use a 3-channel model."
            )
    tt.split_image_auto(
        str(tif_path),
        prefix_name=file_base_name,
        path_save_dir=str(tiles_dir),
        size=size,
        slide=slide,
        fiter_zero=filter_zero,
        path_save_split_info=str(split_info_path),
        **kwargs,
    )


def run_dbbanet_inference(
    *,
    checkpoint_path: str | Path,
    input_dir: str | Path,
    masks_dir: str | Path,
    probs_dir: str | Path,
    num_classes: int,
    input_channels: int,
    tile_size: int,
    cuda_id: str | int,
    save_prob: bool = True,
) -> Dict[str, Any]:
    ensure_workspace_dependencies()
    import torch
    from CropMapping.DBBANet.network.DBBANet.model import DBBANet
    from CropMapping.DBBANet import infer as dbbanet_infer

    masks_path = Path(masks_dir)
    probs_path = Path(probs_dir)
    masks_path.mkdir(parents=True, exist_ok=True)
    probs_path.mkdir(parents=True, exist_ok=True)

    os.environ["CUDA_VISIBLE_DEVICES"] = str(cuda_id)

    net = DBBANet(num_class=int(num_classes), input_channels=int(input_channels)).cuda()
    net.load_state_dict(torch.load(str(checkpoint_path)))

    opt = SimpleNamespace(
        gpu_id=str(cuda_id),
        model_name="DBBANet",
        segclass=int(num_classes),
        trainsize=int(tile_size),
        input_channels=int(input_channels),
        input_dir=str(input_dir),
        output_dir=str(masks_path),
        path_checkpoint=str(checkpoint_path),
        save_prob=bool(save_prob),
    )
    dbbanet_infer.batch_inference(net, opt, save_prob=bool(save_prob))

    generated_prob_dir = masks_path.parent / "prob_maps"
    if save_prob and generated_prob_dir.exists() and generated_prob_dir.resolve() != probs_path.resolve():
        clear_image_files(probs_path)
        for prob_file in generated_prob_dir.iterdir():
            if prob_file.is_file():
                shutil.move(str(prob_file), str(probs_path / prob_file.name))
        try:
            generated_prob_dir.rmdir()
        except OSError:
            pass

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "mask_count": count_images(masks_path),
        "prob_count": count_images(probs_path, {".tif", ".tiff", ".npy"}),
    }


def postprocess_prob_blocks(
    *,
    prob_mask_folder: str | Path,
    post_mask_folder: str | Path,
    post_prob_mask_folder: str | Path,
    source_tif: str | Path,
    num_classes: int,
    block_size: int,
    slide_size: int,
    high_conf_thresh: float,
    low_conf_thresh: float,
    min_patch_area: float,
    hole_fill_area: float,
    max_workers: int,
) -> tuple[str, str]:
    ensure_workspace_dependencies()
    from cztools import zwfl_tools as zt

    avg_res = zt.get_image_resolution(str(source_tif))
    return zt.batch_postprocess_prob_blocks(
        prob_mask_folder=str(prob_mask_folder),
        post_mask_folder=str(post_mask_folder),
        post_prob_mask_folder=str(post_prob_mask_folder),
        global_avg_res=avg_res,
        num_classes=int(num_classes),
        block_size=int(block_size),
        slide_size=int(slide_size),
        high_conf_thresh=float(high_conf_thresh),
        low_conf_thresh=float(low_conf_thresh),
        min_patch_area=float(min_patch_area),
        hole_fill_area=float(hole_fill_area),
        max_workers=int(max_workers),
        desc="crop probability block postprocess",
    )


def ts_image_stack_encode(
    *,
    input_folder: str | Path,
    output_folder: str | Path,
    tag: str,
    start_date: str,
    end_date: str,
    base_start_date: str,
    base_end_date: str,
    patch_size: int,
    num_time_steps: int,
    fill_strategy: str,
) -> None:
    """按 DBL 时序窗口规则堆叠 Sentinel-2 影像，并生成 npy patch。"""
    ensure_workspace_dependencies()
    from cztools import zwfl_tools as zt

    Path(output_folder).mkdir(parents=True, exist_ok=True)
    zt.ts_image_stack_encode(
        input_folder=str(input_folder),
        output_folder=str(output_folder),
        tag=tag,
        start_date=start_date,
        end_date=end_date,
        base_start_date=base_start_date,
        base_end_date=base_end_date,
        patch_size=int(patch_size),
        num_time_steps=int(num_time_steps),
        fill_strategy=fill_strategy,
    )


def _move_generated_infer_outputs(source_dir: Path, target_dir: Path, suffixes: set[str]) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    clear_image_files(target_dir, suffixes)
    if not source_dir.exists() or source_dir.resolve() == target_dir.resolve():
        return
    for item in source_dir.iterdir():
        if item.is_file() and item.suffix.lower() in suffixes:
            shutil.move(str(item), str(target_dir / item.name))
    try:
        source_dir.rmdir()
    except OSError:
        pass


def run_zwfl_seg_inference(
    *,
    infer_data_dir: str | Path,
    checkpoint_path: str | Path,
    infer_res_dir: str | Path,
    masks_dir: str | Path,
    probs_dir: str | Path,
    geo_info_path: str | Path,
    original_tif_dir: str | Path,
    num_classes: int,
    device: str,
    batch_size: int,
    num_workers: int,
    model_type: str,
    norm_folder: str | Path | None = None,
    spatial_attn_mode: str = "cascade",
    use_unmix: bool = False,
    num_endmembers: int = 10,
    gpu_ids: str | list[int] | None = None,
) -> Dict[str, Any]:
    """执行 DBL/DBL-SR patch 推理；DBL-SR 的 batch_size 直接来自配置。"""
    ensure_workspace_dependencies()
    from cztools import zwfl_tools as zt

    infer_root = Path(infer_res_dir)
    infer_root.mkdir(parents=True, exist_ok=True)
    zt.zwfl_seg_inference(
        infer_data_dir=str(infer_data_dir),
        model_path=str(checkpoint_path),
        infer_res_dir=str(infer_root),
        geo_info_path=str(geo_info_path),
        original_tif_dir=str(original_tif_dir),
        num_classes=int(num_classes),
        device=device,
        batch_size=int(batch_size),
        num_workers=int(num_workers),
        model_type=model_type,
        norm_folder=str(norm_folder) if norm_folder else None,
        spatial_attn_mode=spatial_attn_mode,
        use_unmix=bool(use_unmix),
        num_endmembers=int(num_endmembers),
        gpu_ids=gpu_ids,
    )

    generated_masks = infer_root / "preds_mask"
    generated_probs = infer_root / "probs_map"
    _move_generated_infer_outputs(generated_masks, Path(masks_dir), {".tif", ".tiff"})
    _move_generated_infer_outputs(generated_probs, Path(probs_dir), {".tif", ".tiff", ".npy"})

    return {
        "mask_count": count_images(masks_dir, {".tif", ".tiff"}),
        "prob_count": count_images(probs_dir, {".tif", ".tiff", ".npy"}),
    }


def s2_mask_to_entire_tif(
    *,
    masks_dir: str | Path,
    geo_info_path: str | Path,
    reference_tif_dir: str | Path,
    output_tif: str | Path,
    class_mapping: Dict[int, str],
) -> None:
    ensure_workspace_dependencies()
    from cztools import zwfl_tools as zt

    zt.mask_to_entire_tif(
        preds_dir=str(masks_dir),
        geo_info_path=str(geo_info_path),
        reference_tif_dir=str(reference_tif_dir),
        output_tif=str(output_tif),
        class_mapping=class_mapping,
    )


def s2_prob_to_entire_tif(
    *,
    probs_dir: str | Path,
    geo_info_path: str | Path,
    reference_tif_dir: str | Path,
    output_tif: str | Path,
    class_mapping: Dict[int, str],
) -> None:
    ensure_workspace_dependencies()
    from cztools import zwfl_tools as zt

    zt.prob_to_entire_tif(
        probs_dir=str(probs_dir),
        geo_info_path=str(geo_info_path),
        reference_tif_dir=str(reference_tif_dir),
        output_tif=str(output_tif),
        class_mapping=class_mapping,
    )


def s2_semantic_postprocess(
    *,
    input_tif: str | Path,
    output_tif: str | Path,
    num_classes: int,
    high_conf_thresh: float,
    low_conf_thresh: float,
    min_patch_area: float,
    hole_fill_area: float,
    is_prob_map: bool = True,
) -> None:
    ensure_workspace_dependencies()
    from cztools import zwfl_tools as zt

    zt.run_semantic_postprocess(
        input_path=str(input_tif),
        output_path=str(output_tif),
        num_classes=int(num_classes),
        high_conf_thresh=float(high_conf_thresh),
        low_conf_thresh=float(low_conf_thresh),
        min_patch_area=float(min_patch_area),
        hole_fill_area=float(hole_fill_area),
        is_prob_map=bool(is_prob_map),
    )


def s2_infer_visible_png(
    *,
    patch_dir: str | Path,
    pred_dir: str | Path,
    geo_info_path: str | Path,
    output_dir: str | Path,
    class_mapping: Dict[int, str],
    dataset_type: str,
) -> None:
    ensure_workspace_dependencies()
    from cztools import zwfl_tools as zt

    zt.infer_visible_png(
        patch_dir=str(patch_dir),
        pred_dir=str(pred_dir),
        geo_info_path=str(geo_info_path),
        output_dir=str(output_dir),
        class_mapping=class_mapping,
        dataset_type=dataset_type,
    )


def s2_zwfl_stats_to_zrtx(
    *,
    input_tif: str | Path,
    path_zrtx: str | Path,
    class_mapping: Dict[int, str],
    output_shp: str | Path,
    chunk_size: int,
    thread_num: int,
) -> str:
    ensure_workspace_dependencies()
    from cztools import zwfl_tools as zt

    return str(
        zt.zwfl_stats_to_zrtx(
            path_mask_tif=str(input_tif),
            path_zrtx=str(path_zrtx),
            class_mapping=class_mapping,
            zonal_result_path=str(output_shp),
            chunk_size=int(chunk_size),
            thread_num=int(thread_num),
        )
    )

def prob_2_entire_tif(
    *,
    prob_dir: str | Path,
    split_info_path: str | Path,
    output_tif: str | Path,
    category_info: List[Dict[str, Any]],
    tag: str,
    no_data_value: int | float = 0,
) -> None:
    ensure_workspace_dependencies()
    from cztools import tif_tools as tt

    tt.prob_2_entire_tif(
        path_prob_dir=str(prob_dir),
        path_split_info=str(split_info_path),
        path_save=str(output_tif),
        category_info=category_info,
        tag=tag,
        no_data_value=no_data_value,
    )


def mask_2_entire_tif(
    *,
    masks_dir: str | Path,
    split_info_path: str | Path,
    output_tif: str | Path,
    category_info: List[Dict[str, Any]],
    no_data_value: int = 255,
) -> None:
    mask_2_shapefile(
        masks_dir=masks_dir,
        split_info_path=split_info_path,
        output_path=output_tif,
        category_info=category_info,
        type_tif=True,
        no_data_value=no_data_value,
    )


def mask_2_shapefile(
    *,
    masks_dir: str | Path,
    split_info_path: str | Path,
    output_path: str | Path,
    category_info: List[Dict[str, Any]],
    type_tif: bool = False,
    no_data_value: int = 255,
) -> None:
    ensure_workspace_dependencies()
    from cztools import tif_tools as tt

    tt.mask_2_shapefile(
        path_mask_dir=str(masks_dir),
        path_split_info=str(split_info_path),
        path_save=str(output_path),
        category_info=category_info,
        type_tif=type_tif,
        no_data_value=no_data_value,
    )


def fix_shp_class_names(shp_path: str | Path, category_info: List[Dict[str, Any]]) -> int:
    import geopandas as gpd

    path = Path(shp_path)
    gdf = gpd.read_file(path, ignore_fields=["fid"], encoding="utf-8")
    mapping = {int(c["id"]): str(c["name"]) for c in category_info}
    if "class_id" not in gdf.columns:
        raise ValueError(f"Shapefile is missing required class_id field: {path}")
    gdf = gdf[gdf["class_id"].isin(mapping)].copy()
    gdf["class_name"] = gdf["class_id"].map(mapping)
    gdf["class_name"] = gdf["class_name"].astype(str).str.strip()
    gdf.to_file(path, encoding="utf-8", driver="ESRI Shapefile")
    return len(gdf)


def zwfl_stats_to_zrtx(
    *,
    input_tif: str | Path,
    path_zrtx: str | Path,
    class_mapping: Dict[int, str],
    output_shp: str | Path,
    chunk_size: int,
    thread_num: int,
) -> str:
    ensure_workspace_dependencies()
    from cztools import zwfl_tools as zt

    return str(
        zt.zwfl_stats_to_zrtx(
            path_mask_tif=str(input_tif),
            path_zrtx=str(path_zrtx),
            class_mapping=class_mapping,
            zonal_result_path=str(output_shp),
            chunk_size=int(chunk_size),
            thread_num=int(thread_num),
        )
    )


def save_mask_visualizations(
    *,
    masks_dir: str | Path,
    tiles_dir: str | Path,
    category_info: List[Dict[str, Any]],
    vis_dir: str | Path,
    max_show: int,
) -> int:
    ensure_workspace_dependencies()
    from cztools import polygan_tools as pt

    before = count_images(vis_dir, {".png"})
    pt.show_mask_vis(
        infer_mask_folder=str(masks_dir),
        slice_tif_folder=str(tiles_dir),
        category_info=category_info,
        vis_dir=str(vis_dir),
        max_show=int(max_show),
    )
    after = count_images(vis_dir, {".png"})
    return max(0, after - before)


PATCH_SUFFIXES = {".npy"}
PATCH_EXCLUDE_STEMS = {"geo_info", "mean", "std"}


@dataclass(frozen=True)
class CropS2SegPaths:
    patches_dir: Path
    geo_info: Path
    infer_masks: Path
    infer_probs: Path
    output_raw_mask_tif: Path
    output_prob_tif: Path
    output_post_mask_tif: Path
    output_shp: Path
    categories: Path


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


def _parse_int_list(value: Any) -> List[int] | None:
    if value is None or value == "":
        return None
    if isinstance(value, str):
        items = [item.strip() for item in value.split(",") if item.strip()]
    else:
        items = list(value)
    return [int(item) for item in items]


def _parse_first_gpu(value: Any) -> str | None:
    if value is None or value == "":
        return None
    if isinstance(value, (list, tuple)):
        raw = str(value[0]) if value else ""
    else:
        raw = str(value).split(",")[0].strip()
    if not raw:
        return None
    lowered = raw.lower()
    if lowered == "cpu" or lowered.startswith("cuda"):
        return raw
    return f"cuda:{raw}"


def _clear_patch_files(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for item in path.iterdir():
        if item.is_file() and item.suffix.lower() in PATCH_SUFFIXES:
            item.unlink()


def _build_patch_manifest(patches_dir: Path, output_path: Path) -> Dict[str, Any]:
    patches: List[Dict[str, str]] = []
    for path in sorted(patches_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in PATCH_SUFFIXES:
            continue
        if path.stem in PATCH_EXCLUDE_STEMS or "stats" in path.stem.lower():
            continue
        patches.append({"id": path.stem, "path": str(path)})
    manifest = {"tile_count": len(patches), "tiles": patches, "kind": "npy_patch"}
    output_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


class CropClassficationS2BaseAlgorithm:
    """Sentinel-2 multi-temporal crop segmentation shared implementation."""

    name = "crop_classfication_s2_base"
    category_info: Sequence[Dict[str, Any]] = ()
    default_model_type = "Cascade"
    checkpoint_env = "CROP_CLASSFICATION_S2_SEG_CKPT"
    default_patch_size = 128
    default_num_time_steps = 12
    default_batch_size = 8
    default_num_workers = 8
    default_morphology_enabled = False
    output_label = "S2Seg"
    raw_label = "S2SegRaw"
    prob_label = "S2SegProb"
    post_label = "S2SegPost"
    is_sr_variant = False

    def _algorithm_cfg(self, context: JobContext) -> Dict[str, Any]:
        return context.section("algorithm")

    def _input_cfg(self, context: JobContext) -> Dict[str, Any]:
        return context.section("input")

    def _input_folder(self, context: JobContext) -> Path:
        input_cfg = self._input_cfg(context)
        return Path(input_cfg.get("tif_folder") or input_cfg.get("folder") or input_cfg.get("tif"))

    def _tag(self, context: JobContext) -> str:
        for section_name in ("algorithm", "postprocess", "input"):
            value = context.section(section_name).get("tag")
            if value:
                return str(value)
        return context.file_base_name

    def _date_value(self, context: JobContext, key: str, default: str | None = None) -> str:
        for section_name in ("tiling", "algorithm", "input"):
            value = context.section(section_name).get(key)
            if value:
                return str(value)
        if default is not None:
            return default
        raise ValueError(f"Missing required temporal config: {key}")

    def _start_date(self, context: JobContext) -> str:
        return self._date_value(context, "start_date")

    def _end_date(self, context: JobContext) -> str:
        return self._date_value(context, "end_date")

    def _base_start_date(self, context: JobContext) -> str:
        return self._date_value(context, "base_start_date", self._start_date(context))

    def _base_end_date(self, context: JobContext) -> str:
        return self._date_value(context, "base_end_date", self._end_date(context))

    def _ai_date(self, context: JobContext) -> str:
        explicit = self._algorithm_cfg(context).get("ai_date") or context.section("postprocess").get("ai_date")
        return str(explicit) if explicit else datetime.now().strftime("%Y%m%d")

    def _category_info(self, context: JobContext, *, filtered: bool = False) -> List[Dict[str, Any]]:
        algorithm_cfg = self._algorithm_cfg(context)
        category_info: List[Dict[str, Any]] = [dict(item) for item in self.category_info]
        if algorithm_cfg.get("categories"):
            category_data = load_config(algorithm_cfg["categories"])
            loaded_categories = category_data.get("categories", category_data)
            if not isinstance(loaded_categories, list):
                raise ValueError("algorithm.categories must point to a list or a mapping with a categories list")
            category_info = loaded_categories

        if not filtered:
            return category_info
        remain_ids = _parse_int_list(context.section("postprocess").get("remain_ids"))
        if remain_ids is None:
            return category_info
        remain_set = set(remain_ids)
        return [item for item in category_info if int(item["id"]) in remain_set]

    def _class_mapping(self, context: JobContext, *, filtered: bool = False) -> Dict[int, str]:
        return {int(item["id"]): str(item["name"]) for item in self._category_info(context, filtered=filtered)}

    def _paths(self, context: JobContext) -> CropS2SegPaths:
        post_cfg = context.section("postprocess")
        tag = self._tag(context)
        start_date = self._start_date(context)
        end_date = self._end_date(context)
        ai_date = self._ai_date(context)
        date_part = f"YX{start_date}~{end_date}_AI{ai_date}"

        raw_mask = Path(
            post_cfg.get("output_raw_mask_tif")
            or post_cfg.get("output_mask_tif")
            or (context.artifacts.post_dir / f"ZWFL_{self.raw_label}_{tag}_{date_part}.tif")
        )
        prob_tif = Path(post_cfg.get("output_prob_tif") or (context.artifacts.post_dir / f"ZWFL_{self.prob_label}_{tag}_{date_part}.tif"))
        post_mask = Path(post_cfg.get("output_post_mask_tif") or (context.artifacts.post_dir / f"ZWFL_{self.post_label}_{tag}_{date_part}.tif"))
        output_shp = Path(post_cfg.get("output_shp") or (context.artifacts.post_dir / "ZWFL" / f"ZWFL_{self.output_label}_{tag}_{date_part}.shp"))
        return CropS2SegPaths(
            patches_dir=context.artifacts.tiles_dir,
            geo_info=context.artifacts.tiles_dir / "geo_info.npy",
            infer_masks=context.artifacts.masks_dir,
            infer_probs=context.artifacts.probs_dir,
            output_raw_mask_tif=raw_mask,
            output_prob_tif=prob_tif,
            output_post_mask_tif=post_mask,
            output_shp=output_shp,
            categories=context.artifacts.post_dir / "categories.json",
        )

    def _checkpoint(self, context: JobContext) -> str:
        algorithm_cfg = self._algorithm_cfg(context)
        checkpoint = (
            algorithm_cfg.get("checkpoint")
            or algorithm_cfg.get("model_path")
            or algorithm_cfg.get("weights")
            or os.environ.get(self.checkpoint_env)
        )
        if not checkpoint:
            raise ValueError(f"Missing checkpoint: set algorithm.checkpoint or {self.checkpoint_env}")
        return str(checkpoint)

    def _model_type(self, context: JobContext) -> str:
        return str(self._algorithm_cfg(context).get("model_type") or self.default_model_type)

    def _patch_size(self, context: JobContext) -> int:
        tiling = context.section("tiling")
        return int(tiling.get("patch_size", tiling.get("size", self.default_patch_size)))

    def _num_time_steps(self, context: JobContext) -> int:
        tiling = context.section("tiling")
        return int(tiling.get("num_time_steps", self._algorithm_cfg(context).get("num_time_steps", self.default_num_time_steps)))

    def _device(self, context: JobContext) -> str:
        infer_cfg = context.section("infer")
        explicit = infer_cfg.get("device")
        if explicit:
            return str(explicit)
        gpu_ids = infer_cfg.get("gpu_ids")
        if gpu_ids:
            return _parse_first_gpu(gpu_ids) or "cuda:0"
        cuda_id = infer_cfg.get("cuda_id")
        return _parse_first_gpu(cuda_id) or "cuda:0"

    def _gpu_ids(self, context: JobContext) -> Any:
        infer_cfg = context.section("infer")
        gpu_ids = infer_cfg.get("gpu_ids")
        if gpu_ids is not None:
            return gpu_ids
        cuda_id = infer_cfg.get("cuda_id")
        if self.is_sr_variant and cuda_id is not None and "," in str(cuda_id):
            return cuda_id
        return None

    def preprocess(self, context: JobContext, metrics: StageMetrics) -> None:
        tiling = context.section("tiling")
        paths = self._paths(context)
        input_folder = self._input_folder(context)
        patch_size = self._patch_size(context)
        num_time_steps = self._num_time_steps(context)
        fill_strategy = str(tiling.get("fill_strategy", self._algorithm_cfg(context).get("fill_strategy", "zero")))

        _clear_patch_files(paths.patches_dir)
        # 关键步骤：按训练时固定时间窗编码 Sentinel-2 时序影像。
        ts_image_stack_encode(
            input_folder=input_folder,
            output_folder=paths.patches_dir,
            tag=self._tag(context),
            start_date=self._start_date(context),
            end_date=self._end_date(context),
            base_start_date=self._base_start_date(context),
            base_end_date=self._base_end_date(context),
            patch_size=patch_size,
            num_time_steps=num_time_steps,
            fill_strategy=fill_strategy,
        )
        manifest = _build_patch_manifest(paths.patches_dir, context.artifacts.manifest)

        metrics.values.update(
            {
                "input_folder": str(input_folder),
                "patches_dir": str(paths.patches_dir),
                "geo_info": str(paths.geo_info),
                "manifest": str(context.artifacts.manifest),
                "tile_count": manifest["tile_count"],
                "patch_size": patch_size,
                "num_time_steps": num_time_steps,
                "start_date": self._start_date(context),
                "end_date": self._end_date(context),
                "base_start_date": self._base_start_date(context),
                "base_end_date": self._base_end_date(context),
                "fill_strategy": fill_strategy,
                "tag": self._tag(context),
            }
        )

    def infer(self, context: JobContext, metrics: StageMetrics) -> None:
        infer_cfg = context.section("infer")
        algorithm_cfg = self._algorithm_cfg(context)
        paths = self._paths(context)
        manifest = load_manifest(context.artifacts.manifest)
        tile_count = int(manifest.get("tile_count", 0))
        checkpoint = self._checkpoint(context)
        batch_size = int(infer_cfg.get("batch_size", self.default_batch_size))
        num_workers = int(infer_cfg.get("num_workers", self.default_num_workers))
        model_type = self._model_type(context)
        norm_folder = algorithm_cfg.get("norm_folder")
        gpu_ids = self._gpu_ids(context)

        clear_image_files(paths.infer_masks, {".tif", ".tiff"})
        clear_image_files(paths.infer_probs, {".tif", ".tiff", ".npy"})
        started = time.time()
        # 关键步骤：S2SR 显存占用较大，batch_size 从 infer.batch_size 透传到底层 DataLoader。
        infer_stats = run_zwfl_seg_inference(
            infer_data_dir=paths.patches_dir,
            checkpoint_path=checkpoint,
            infer_res_dir=context.artifacts.infer_dir,
            masks_dir=paths.infer_masks,
            probs_dir=paths.infer_probs,
            geo_info_path=paths.geo_info,
            original_tif_dir=self._input_folder(context),
            num_classes=len(self._category_info(context, filtered=False)),
            device=self._device(context),
            batch_size=batch_size,
            num_workers=num_workers,
            model_type=model_type,
            norm_folder=norm_folder,
            spatial_attn_mode=str(algorithm_cfg.get("spatial_attn_mode", "cascade")),
            use_unmix=_as_bool(algorithm_cfg.get("use_unmix"), False),
            num_endmembers=int(algorithm_cfg.get("num_endmembers", 10)),
            gpu_ids=gpu_ids,
        )
        infer_seconds = time.time() - started

        metrics.values.update(
            {
                "checkpoint": checkpoint,
                "model_type": model_type,
                "norm_folder": str(norm_folder) if norm_folder else None,
                "device": self._device(context),
                "gpu_ids": gpu_ids,
                "batch_size": batch_size,
                "num_workers": num_workers,
                "num_classes": len(self._category_info(context, filtered=False)),
                "tile_count": tile_count,
                "mask_count": int(infer_stats.get("mask_count", 0)),
                "prob_count": int(infer_stats.get("prob_count", 0)),
                "masks_dir": str(paths.infer_masks),
                "probs_dir": str(paths.infer_probs),
                "gpu_infer_seconds": round(infer_seconds, 6),
                "tile_fps": round(tile_count / infer_seconds, 6) if infer_seconds > 0 else None,
                "spatial_attn_mode": algorithm_cfg.get("spatial_attn_mode") if self.is_sr_variant else None,
                "use_unmix": _as_bool(algorithm_cfg.get("use_unmix"), False) if self.is_sr_variant else None,
                "num_endmembers": int(algorithm_cfg.get("num_endmembers", 10)) if self.is_sr_variant else None,
            }
        )

    def postprocess(self, context: JobContext, metrics: StageMetrics) -> None:
        post_cfg = context.section("postprocess")
        paths = self._paths(context)
        class_mapping_full = self._class_mapping(context, filtered=False)
        class_mapping_filtered = self._class_mapping(context, filtered=True)

        merge_mask = _as_bool(post_cfg.get("merge_mask"), True)
        merge_prob = _as_bool(post_cfg.get("merge_prob"), True)
        if merge_mask:
            paths.output_raw_mask_tif.parent.mkdir(parents=True, exist_ok=True)
            s2_mask_to_entire_tif(
                masks_dir=paths.infer_masks,
                geo_info_path=paths.geo_info,
                reference_tif_dir=self._input_folder(context),
                output_tif=paths.output_raw_mask_tif,
                class_mapping=class_mapping_full,
            )
        if merge_prob:
            paths.output_prob_tif.parent.mkdir(parents=True, exist_ok=True)
            s2_prob_to_entire_tif(
                probs_dir=paths.infer_probs,
                geo_info_path=paths.geo_info,
                reference_tif_dir=self._input_folder(context),
                output_tif=paths.output_prob_tif,
                class_mapping=class_mapping_full,
            )

        morphology_cfg = post_cfg.get("morphology") if isinstance(post_cfg.get("morphology"), dict) else {}
        morphology_enabled = _as_bool(post_cfg.get("morphology_enabled"), _as_bool(morphology_cfg.get("enabled"), self.default_morphology_enabled))
        final_raster = paths.output_prob_tif if merge_prob else paths.output_raw_mask_tif
        if morphology_enabled:
            if not merge_prob:
                raise ValueError("morphology postprocess requires merge_prob=true because it expects a probability map")
            paths.output_post_mask_tif.parent.mkdir(parents=True, exist_ok=True)
            # 关键步骤：概率图形态学后处理可开关，普通 S2 默认关闭，S2SR 默认开启。
            s2_semantic_postprocess(
                input_tif=paths.output_prob_tif,
                output_tif=paths.output_post_mask_tif,
                num_classes=len(class_mapping_full),
                high_conf_thresh=float(morphology_cfg.get("high_conf_thresh", post_cfg.get("high_conf_thresh", 0.5))),
                low_conf_thresh=float(morphology_cfg.get("low_conf_thresh", post_cfg.get("low_conf_thresh", 0.1))),
                min_patch_area=float(morphology_cfg.get("min_patch_area", post_cfg.get("min_patch_area", 20))),
                hole_fill_area=float(morphology_cfg.get("hole_fill_area", post_cfg.get("hole_fill_area", 20))),
                is_prob_map=True,
            )
            final_raster = paths.output_post_mask_tif

        zrtx_path = self._input_cfg(context).get("zrtx") or self._input_cfg(context).get("path_zrtx") or post_cfg.get("path_zrtx")
        zrtx_enabled = _as_bool(post_cfg.get("zrtx_stats"), bool(zrtx_path))
        feature_count = None
        if zrtx_enabled:
            if not zrtx_path:
                raise ValueError("postprocess.zrtx_stats is true but no input.zrtx/path_zrtx was provided")
            source_name = str(post_cfg.get("zrtx_source", "post_mask" if morphology_enabled else "prob"))
            if source_name == "mask":
                stats_raster = paths.output_raw_mask_tif
            elif source_name == "post_mask":
                stats_raster = paths.output_post_mask_tif
            else:
                stats_raster = paths.output_prob_tif
            s2_zwfl_stats_to_zrtx(
                input_tif=stats_raster,
                path_zrtx=zrtx_path,
                class_mapping=class_mapping_filtered,
                output_shp=paths.output_shp,
                chunk_size=int(post_cfg.get("zrtx_chunk_size", 100000)),
                thread_num=int(post_cfg.get("zrtx_thread_num", 20)),
            )
            try:
                import geopandas as gpd

                feature_count = len(gpd.read_file(paths.output_shp, ignore_fields=["fid"]))
            except Exception:
                feature_count = None
            final_raster = stats_raster

        vis_count = 0
        if _as_bool(post_cfg.get("save_vis"), False):
            before = count_images(context.artifacts.vis_dir, {".png"})
            s2_infer_visible_png(
                patch_dir=paths.patches_dir,
                pred_dir=paths.infer_masks,
                geo_info_path=paths.geo_info,
                output_dir=context.artifacts.vis_dir,
                class_mapping=class_mapping_full,
                dataset_type=self._model_type(context),
            )
            after = count_images(context.artifacts.vis_dir, {".png"})
            vis_count = max(0, after - before)

        paths.categories.parent.mkdir(parents=True, exist_ok=True)
        paths.categories.write_text(
            json.dumps(self._category_info(context, filtered=True), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        metrics.values.update(
            {
                "masks_dir": str(paths.infer_masks),
                "probs_dir": str(paths.infer_probs),
                "geo_info": str(paths.geo_info),
                "output_raw_mask_tif": str(paths.output_raw_mask_tif) if merge_mask else None,
                "output_prob_tif": str(paths.output_prob_tif) if merge_prob else None,
                "output_post_mask_tif": str(paths.output_post_mask_tif) if morphology_enabled else None,
                "output_shp": str(paths.output_shp) if zrtx_enabled else None,
                "final_raster": str(final_raster),
                "zrtx_stats": zrtx_enabled,
                "path_zrtx": str(zrtx_path) if zrtx_path else None,
                "feature_count": feature_count,
                "category_count": len(class_mapping_filtered),
                "categories": str(paths.categories),
                "morphology_enabled": morphology_enabled,
                "vis_count": vis_count,
            }
        )


def _create_logger() -> logging.Logger:
    adapter_logger = logging.getLogger(__name__)
    adapter_logger.setLevel(logging.INFO)
    adapter_logger.propagate = False
    if not adapter_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
        adapter_logger.addHandler(handler)
    return adapter_logger


logger = _create_logger()


def _ensure_cztools_importable() -> None:
    workspace_root = Path(__file__).resolve().parents[2]
    for candidate in (os.environ.get("CZTOOLS_ROOT"), str(workspace_root / "cztools")):
        if candidate and Path(candidate).exists() and candidate not in sys.path:
            sys.path.insert(0, candidate)


def load_model(path: str | Path) -> Any:
    _ensure_cztools_importable()
    from cztools.infer.sentinel2_xgboost_runtime import load_xgboost_model

    logger.info("正在加载推理组件")
    try:
        model = load_xgboost_model(path)
    except Exception:
        raise RuntimeError("推理组件加载失败，请检查配置和运行环境") from None
    logger.info("推理组件加载完成")
    return model


def build_feature_stack(
    *,
    input_folder: str | Path,
    output_path: str | Path,
    months: Sequence[int | str],
    model: Any,
    feature_mode: str,
    filename_list: Sequence[str] | None,
) -> Dict[str, Any]:
    _ensure_cztools_importable()
    from cztools.infer.sentinel2_xgboost_runtime import build_feature_stack as build

    logger.info(
        "开始构建多时相特征影像：输入目录=%s，月份=%s，输出=%s",
        input_folder,
        list(months),
        output_path,
    )
    result = build(
        input_folder=input_folder,
        output_path=output_path,
        months=months,
        model=model,
        feature_mode=feature_mode,
        filename_list=filename_list,
    )
    logger.info(
        "多时相特征影像构建完成：原始波段数=%s，总特征数=%s，缺失月份=%s",
        result.get("source_band_count"),
        result.get("feature_count"),
        result.get("missing_months"),
    )
    for month, selected_path in result.get("selected_files", {}).items():
        logger.info("月份影像选择：月份=%s，影像=%s", month, selected_path or "零值填充")
    return result


def predict_raster(
    *,
    model: Any,
    feature_tif: str | Path,
    mask_tif: str | Path,
    probability_tif: str | Path,
    class_mapping: Mapping[int | str, str],
) -> Dict[str, Any]:
    _ensure_cztools_importable()
    from cztools.infer.sentinel2_xgboost_runtime import predict_raster as predict

    logger.info("开始执行栅格推理：输入=%s，类别=%s", feature_tif, dict(class_mapping))
    result = predict(
        model=model,
        feature_tif=feature_tif,
        mask_tif=mask_tif,
        probability_tif=probability_tif,
        class_mapping=class_mapping,
    )
    logger.info(
        "栅格推理完成：处理窗口数=%s，像素数=%s，各类别像素数=%s",
        result.get("window_count"),
        result.get("pixel_count"),
        result.get("class_pixel_counts"),
    )
    logger.info("分类结果已保存：%s", result.get("mask_tif"))
    logger.info("概率结果已保存：%s", result.get("probability_tif"))
    return result


def semantic_postprocess(
    *,
    input_path: str | Path,
    output_path: str | Path,
    num_classes: int,
    high_conf_thresh: float,
    low_conf_thresh: float,
    min_patch_area: float,
    hole_fill_area: float,
) -> None:
    _ensure_cztools_importable()
    from cztools import zwfl_tools

    logger.info("开始执行语义后处理：输入=%s，输出=%s", input_path, output_path)
    zwfl_tools.run_semantic_postprocess(
        input_path=str(input_path),
        output_path=str(output_path),
        num_classes=int(num_classes),
        high_conf_thresh=float(high_conf_thresh),
        low_conf_thresh=float(low_conf_thresh),
        min_patch_area=float(min_patch_area),
        hole_fill_area=float(hole_fill_area),
        is_prob_map=True,
    )


def statistics_to_zrtx(
    *,
    raster_path: str | Path,
    zrtx_path: str | Path,
    class_mapping: Mapping[int | str, str],
    output_shp: str | Path,
    chunk_size: int,
    thread_num: int,
) -> str:
    _ensure_cztools_importable()
    from cztools import zwfl_tools

    logger.info(
        "开始统计自然田型：输入栅格=%s，自然田型=%s，输出=%s，线程数=%s",
        raster_path,
        zrtx_path,
        output_shp,
        thread_num,
    )
    result = str(
        zwfl_tools.zwfl_stats_to_zrtx(
            path_mask_tif=str(raster_path),
            path_zrtx=str(zrtx_path),
            class_mapping={str(key): str(value) for key, value in class_mapping.items()},
            zonal_result_path=str(output_shp),
            chunk_size=int(chunk_size),
            thread_num=int(thread_num),
        )
    )
    logger.info("自然田型统计完成：%s", result)
    return result
