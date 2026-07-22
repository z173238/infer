from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

from ht_infer.adapters import cztools_adapter
from ht_infer.adapters.vector import filter_shp_by_min_area, fix_shp_class_names
from ht_infer.adapters.visualization import save_mask_visualizations
from ht_infer.algorithms.base import Algorithm
from ht_infer.algorithms.garbage_seg.categories import CATEGORY_INFO
from ht_infer.config.loader import load_config
from ht_infer.core.context import JobContext
from ht_infer.core.metrics import StageMetrics
from ht_infer.core.registry import register_algorithm
from ht_infer.io.manifest import build_tile_manifest, load_manifest


class GarbageSegAlgorithm(Algorithm):
    """堆放垃圾（固废）语义分割算法。

    对应旧框架 ``ht_apply/land_cover_segmentation/mtp_gabage_seg_helper.py``：
      - 512 / 384 切图（旧默认值，可由 config.tiling 覆盖）
      - 单类别「堆放垃圾」(id=1)
      - mask -> shp -> 修正 class_name -> 按最小测地面积过滤(平方米)
    """

    name = "garbage_seg"

    def _algorithm_cfg(self, context: JobContext) -> Dict[str, Any]:
        return context.section("algorithm")

    def _resolve_model_paths(self, context: JobContext) -> Tuple[str, str]:
        """路径优先级：config > 环境变量。"""
        algorithm_cfg = self._algorithm_cfg(context)
        config_path = algorithm_cfg.get("config") or os.environ.get("GARBAGE_SEG_CFG", "")
        checkpoint_path = algorithm_cfg.get("checkpoint") or os.environ.get("GARBAGE_SEG_CKPT", "")

        if not config_path:
            raise ValueError(
                "缺少 model config 路径：请设置 algorithm.config，或设置环境变量 GARBAGE_SEG_CFG"
            )
        if not checkpoint_path:
            raise ValueError(
                "缺少 checkpoint 路径：请设置 algorithm.checkpoint，或设置环境变量 GARBAGE_SEG_CKPT"
            )
        return str(config_path), str(checkpoint_path)

    def _category_info(self, context: JobContext) -> List[Dict[str, Any]]:
        algorithm_cfg = self._algorithm_cfg(context)
        category_info = CATEGORY_INFO
        if algorithm_cfg.get("categories"):
            category_data = load_config(algorithm_cfg["categories"])
            loaded_categories = category_data.get("categories", category_data)
            if not isinstance(loaded_categories, list):
                raise ValueError("algorithm.categories must point to a list or a mapping with a categories list")
            category_info = loaded_categories

        remain_ids = context.section("postprocess").get("remain_ids")
        if remain_ids is None:
            return category_info
        remain_set = {int(item) for item in remain_ids}
        return [item for item in category_info if int(item["id"]) in remain_set]

    def preprocess(self, context: JobContext, metrics: StageMetrics) -> None:
        tiling = context.section("tiling")
        size = int(tiling.get("size", 512))
        slide = int(tiling.get("slide", 384))
        filter_zero = bool(tiling.get("filter_zero", True))

        cztools_adapter.split_image_auto(
            tif_path=context.source_tif,
            file_base_name=context.file_base_name,
            tiles_dir=context.artifacts.tiles_dir,
            size=size,
            slide=slide,
            filter_zero=filter_zero,
            split_info_path=context.artifacts.split_info,
        )
        manifest = build_tile_manifest(context.artifacts.tiles_dir, context.artifacts.manifest)

        metrics.values.update(
            {
                "source_tif": str(context.source_tif),
                "tiles_dir": str(context.artifacts.tiles_dir),
                "split_info": str(context.artifacts.split_info),
                "manifest": str(context.artifacts.manifest),
                "tile_count": manifest["tile_count"],
                "tile_size": size,
                "tile_slide": slide,
                "filter_zero": filter_zero,
            }
        )

    def infer(self, context: JobContext, metrics: StageMetrics) -> None:
        infer_cfg = context.section("infer")
        config_path, checkpoint_path = self._resolve_model_paths(context)
        cuda_id = infer_cfg.get("cuda_id", infer_cfg.get("device", "auto"))

        manifest = load_manifest(context.artifacts.manifest)
        tile_count = int(manifest.get("tile_count", 0))

        started = time.time()
        cztools_adapter.seg_inference_mask(
            config_path=config_path,
            checkpoint_path=checkpoint_path,
            image_dir=context.artifacts.tiles_dir,
            result_dir=context.artifacts.masks_dir,
            cuda_id=cuda_id,
        )
        infer_seconds = time.time() - started

        mask_count = len([p for p in context.artifacts.masks_dir.iterdir() if p.is_file()])
        tile_fps = round(tile_count / infer_seconds, 6) if infer_seconds > 0 else None

        metrics.values.update(
            {
                "config": str(config_path),
                "checkpoint": str(checkpoint_path),
                "cuda_id": cuda_id,
                "batch_size": infer_cfg.get("batch_size"),
                "tiles_dir": str(context.artifacts.tiles_dir),
                "masks_dir": str(context.artifacts.masks_dir),
                "tile_count": tile_count,
                "mask_count": mask_count,
                "gpu_infer_seconds": round(infer_seconds, 6),
                "tile_fps": tile_fps,
            }
        )

    def postprocess(self, context: JobContext, metrics: StageMetrics) -> None:
        post_cfg = context.section("postprocess")
        category_info = self._category_info(context)
        output_shp = Path(post_cfg.get("output_shp") or context.artifacts.result_shp)

        # mask -> shp
        cztools_adapter.mask_2_shapefile(
            mask_dir=context.artifacts.masks_dir,
            split_info_path=context.artifacts.split_info,
            output_shp=output_shp,
            category_info=category_info,
        )
        feature_count = fix_shp_class_names(output_shp, category_info)

        # 按最小面积过滤（测地面积，平方米）—— 对应旧 filter_area。
        # min_area_m2 为 None 或 <= 0 时跳过。旧默认值为 100㎡。
        area_filter = None
        min_area_m2 = post_cfg.get("min_area_m2", 100)
        if min_area_m2 is not None and float(min_area_m2) > 0:
            before, after = filter_shp_by_min_area(
                output_shp,
                float(min_area_m2),
                assume_crs=post_cfg.get("area_filter_crs", "EPSG:4326"),
            )
            feature_count = after
            area_filter = {"min_area_m2": float(min_area_m2), "before": before, "after": after}

        # 可选：保存可视化（用全类别表着色）
        vis_count = 0
        if bool(post_cfg.get("save_vis", False)):
            vis_count = save_mask_visualizations(
                tiles_dir=context.artifacts.tiles_dir,
                masks_dir=context.artifacts.masks_dir,
                output_dir=context.artifacts.vis_dir,
                category_info=CATEGORY_INFO,
                max_show=int(post_cfg.get("max_vis", 10)),
            )

        # 可选：合并小面
        merge_cfg = post_cfg.get("merge_small_polygon") or {}
        merged_output = None
        if merge_cfg.get("enabled"):
            threshold = int(merge_cfg.get("threshold", 50))
            merged_output = output_shp.with_name(f"{output_shp.stem}_msp{output_shp.suffix}")
            cztools_adapter.merge_small_areas(
                output_shp, merged_output, threshold, thread_num=int(merge_cfg.get("threads", 16))
            )

        category_path = context.artifacts.post_dir / "categories.json"
        category_path.write_text(json.dumps(category_info, ensure_ascii=False, indent=2), encoding="utf-8")

        metrics.values.update(
            {
                "masks_dir": str(context.artifacts.masks_dir),
                "split_info": str(context.artifacts.split_info),
                "output_shp": str(output_shp),
                "feature_count": feature_count,
                "area_filter": area_filter,
                "category_count": len(category_info),
                "categories": str(category_path),
                "vis_count": vis_count,
                "merged_output": str(merged_output) if merged_output else None,
            }
        )


register_algorithm("garbage_seg", GarbageSegAlgorithm)
