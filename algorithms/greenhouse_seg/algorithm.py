"""
Greenhouse Segmentation 算法插件 — 农业塑料大棚语义分割。

符合 ht_infer 框架 Algorithm 接口:
  preprocess  → 大图切片 (TIF → tiles)
  infer       → GPU 语义分割 (tiles → mask PNGs)
  postprocess → 矢量化输出 (masks → SHP)

模型: SAM ViT-B Encoder + MLP Decoder
性能: mIoU=0.9388, Greenhouse Dice=0.9633
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

# ── 框架依赖 (ht_infer 标准接口) ──────────────────────────────────────
# 在 ht_infer 容器中，这些 import 由框架提供。
# 本地开发时，使用脚本 job_runner.py 模拟框架行为。
try:
    from ht_infer.algorithms.base import Algorithm
    from ht_infer.core.context import JobContext
    from ht_infer.core.metrics import StageMetrics
    from ht_infer.core.registry import register_algorithm
    from ht_infer.io.manifest import build_tile_manifest, load_manifest
    _FRAMEWORK_AVAILABLE = True
except ImportError:
    Algorithm = object
    JobContext = object
    StageMetrics = object
    _FRAMEWORK_AVAILABLE = False
    def register_algorithm(name, cls): pass
    def load_manifest(*args, **kwargs): return {}

from ht_infer.algorithms.greenhouse_seg.categories import CATEGORY_INFO

# ── 默认路径 (可被 config 或环境变量覆盖) ──────────────────────────────
_DEFAULT_CHECKPOINT = os.environ.get(
    "GREENHOUSE_SEGMENTATION_CKPT",
    "",
)
_DEFAULT_IMAGE_SIZE = 448  # 模型训练分辨率

# ── 模型全局缓存 (避免每个 tile 重复加载) ──────────────────────────────
_MODEL_CACHE: Dict[str, Any] = {}


def _get_or_load_model(checkpoint_path: str, cuda_id: int = 0):
    """加载 SAM ViT-B 分割模型 (单例缓存)。"""
    cache_key = f"{checkpoint_path}:{cuda_id}"
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    import torch
    from ht_infer.algorithms.greenhouse_seg.runtime.model import (
        MLPDecoder,
        SAMSegmentationModel,
        SAMViTEncoder,
    )

    image_size = int(
        os.environ.get("GREENHOUSE_SEGMENTATION_IMAGE_SIZE", _DEFAULT_IMAGE_SIZE)
    )
    grid = image_size // 16

    encoder = SAMViTEncoder(image_size=image_size)
    decoder = MLPDecoder(
        in_dim=768, embed_dim=320, num_classes=2,
        num_feature_layers=4, input_patch_size=grid,
        target_size=(image_size, image_size), dropout=0.15,
    )
    model = SAMSegmentationModel(encoder, decoder, [3, 5, 7, 11])

    # Load trained weights
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = ckpt["model_state_dict"]
    if all(k.startswith("module.") for k in state_dict):
        state_dict = {k[7:]: v for k, v in state_dict.items()}
    model.load_state_dict(state_dict, strict=False)

    device = torch.device(f"cuda:{cuda_id}" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()

    _MODEL_CACHE[cache_key] = (model, device, image_size)
    return model, device, image_size


def _predict_tile(model, device, image_size, tile_path: Path, output_path: Path):
    """对单个 tile 执行推理，输出 PNG mask。"""
    import torch
    import cv2
    from torch.cuda.amp import autocast

    IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    IMAGENET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    # 读取 tile
    image = cv2.imread(str(tile_path))
    if image is None:
        raise ValueError(f"Cannot read tile: {tile_path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    original_size = image.shape[:2]

    # 预处理
    image_resized = cv2.resize(image, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
    image_norm = image_resized.astype(np.float32) / 255.0
    image_norm = (image_norm - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(image_norm).permute(2, 0, 1).unsqueeze(0).to(device)

    # 推理
    with torch.no_grad():
        with autocast():
            out = model(tensor)
            logits = out["logits"]

    # 还原到原始分辨率
    if logits.shape[-2:] != original_size:
        logits = torch.nn.functional.interpolate(
            logits, size=original_size, mode="bilinear", align_corners=False,
        )

    mask = logits.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

    # 保存单通道 PNG (像素值 = 类别 ID)
    import cv2
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), mask)


class GreenhouseSegAlgorithm(Algorithm if _FRAMEWORK_AVAILABLE else object):
    """
    农业塑料大棚 & 地膜语义分割算法。

    输入: 高分遥感 TIF (RGB, ~1.2m 分辨率)
    输出: 矢量 SHP (class_id + class_name 属性)

    架构: SAM ViT-B Encoder + MLP Decoder (94.8M, mIoU=0.9388)
    """

    name = "greenhouse_seg"

    def _get_checkpoint_path(self, context) -> str:
        """解析 checkpoint 路径: config > 环境变量 > 默认值."""
        algo_cfg = context.section("algorithm") if hasattr(context, "section") else {}
        return algo_cfg.get("checkpoint") or _DEFAULT_CHECKPOINT

    @staticmethod
    def _build_manifest(tiles_dir: Path, manifest_path: Path) -> dict:
        """构建 tile 清单 (兼容框架 & 本地运行)。"""
        tiles = sorted([p.name for p in tiles_dir.iterdir()
                        if p.suffix in (".tif", ".tiff", ".png")])
        manifest = {"tile_count": len(tiles), "tiles": []}
        for i, name in enumerate(tiles):
            manifest["tiles"].append({"id": i, "filename": name})
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2))
        return manifest

    def _get_category_info(self, context) -> List[Dict[str, Any]]:
        """根据 remain_ids 过滤类别表."""
        try:
            post_cfg = context.section("postprocess")
        except Exception:
            post_cfg = {}
        remain_ids = post_cfg.get("remain_ids")
        if remain_ids is None:
            return CATEGORY_INFO
        remain_set = {int(x) for x in remain_ids}
        return [c for c in CATEGORY_INFO if int(c["id"]) in remain_set]

    # ── Stage 1: Preprocess ───────────────────────────────────────────

    def preprocess(self, context, metrics) -> None:
        """
        切片: 将大 TIF 切成固定大小的 tiles。

        输入: context.source_tif (大图路径)
        输出: tiles/ 目录 + metadata/manifest.json + status/READY_FOR_INFER
        """
        tiling = context.section("tiling")
        size = int(tiling.get("size", 1024))
        slide = int(tiling.get("slide", 768))
        filter_zero = bool(tiling.get("filter_zero", True))

        source_tif = context.source_tif
        if not Path(source_tif).exists():
            raise FileNotFoundError(f"Source TIF not found: {source_tif}")

        tiles_dir = context.artifacts.tiles_dir
        tiles_dir.mkdir(parents=True, exist_ok=True)

        # 小图直接复制为单个 tile (无需切片)
        import cv2
        img = cv2.imread(str(source_tif))
        if img is None:
            raise ValueError(f"Cannot read image: {source_tif}")
        h, w = img.shape[:2]
        if h <= size and w <= size:
            base = context.file_base_name
            tile_path = tiles_dir / f"{base}_000000.png"
            cv2.imwrite(str(tile_path), img)
            tile_count = 1
            # 写 split_info
            split_info = {
                "original_size": [h, w], "tile_size": size, "slide": slide,
                "tiles": [{"id": 0, "x": 0, "y": 0, "filename": tile_path.name}],
            }
            Path(context.artifacts.split_info).parent.mkdir(parents=True, exist_ok=True)
            Path(context.artifacts.split_info).write_text(json.dumps(split_info, indent=2))
            manifest = self._build_manifest(tiles_dir, context.artifacts.manifest)
            metrics.values.update({
                "source_tif": str(source_tif),
                "tiles_dir": str(tiles_dir),
                "split_info": str(context.artifacts.split_info),
                "manifest": str(context.artifacts.manifest),
                "tile_count": tile_count,
                "tile_size": size, "tile_slide": slide, "filter_zero": filter_zero,
            })
            return

        # 切片 (优先 cztools，回退 rasterio)
        tile_count = 0
        try:
            from cztools import tif_tools as tt
            tt.split_image_auto(
                tif_path=source_tif,
                file_base_name=context.file_base_name,
                tiles_dir=str(tiles_dir),
                size=size, slide=slide,
                filter_zero=filter_zero,
                split_info_path=str(context.artifacts.split_info),
            )
            tile_count = len(list(tiles_dir.glob("*.tif"))) + len(list(tiles_dir.glob("*.png")))
        except ImportError:
            tile_count = self._split_tif_rasterio(
                source_tif, tiles_dir, size, slide, filter_zero,
                context.file_base_name, context.artifacts.split_info,
            )

        # 生成 manifest
        manifest = self._build_manifest(tiles_dir, context.artifacts.manifest)

        metrics.values.update({
            "source_tif": str(source_tif),
            "tiles_dir": str(tiles_dir),
            "split_info": str(context.artifacts.split_info),
            "manifest": str(context.artifacts.manifest),
            "tile_count": manifest.get("tile_count", tile_count),
            "tile_size": size,
            "tile_slide": slide,
            "filter_zero": filter_zero,
        })

    def _split_tif_rasterio(self, tif_path, tiles_dir, size, slide,
                            filter_zero, base_name, split_info_path):
        """回退方案: 纯 rasterio 切图."""
        try:
            import rasterio
        except ImportError:
            raise ImportError("Need rasterio for tiling. pip install rasterio")

        tiles_dir = Path(tiles_dir)
        with rasterio.open(tif_path) as src:
            h, w = src.height, src.width
            transform = src.transform
            crs = src.crs
            data = src.read()
            bands, _, _ = data.shape

        pad = size - slide  # overlap
        split_info = {"original_size": [h, w], "tile_size": size, "slide": slide, "tiles": []}

        tile_idx = 0
        for y in range(0, h - size + pad + 1, slide):
            y = min(y, h - size)
            for x in range(0, w - size + pad + 1, slide):
                x = min(x, w - size)
                tile = data[:, y:y+size, x:x+size]

                if filter_zero and tile.max() == 0:
                    continue

                tile_path = tiles_dir / f"{base_name}_{tile_idx:06d}.tif"
                with rasterio.open(
                    str(tile_path), "w",
                    driver="GTiff", height=size, width=size,
                    count=bands, dtype=tile.dtype, crs=crs,
                    transform=rasterio.transform.from_bounds(
                        transform[2] + x * transform[0],
                        transform[5] + (y + size) * transform[4],
                        transform[2] + (x + size) * transform[0],
                        transform[5] + y * transform[4],
                        size, size,
                    ),
                ) as dst:
                    dst.write(tile)

                split_info["tiles"].append({
                    "id": tile_idx, "x": int(x), "y": int(y),
                    "filename": tile_path.name,
                })
                tile_idx += 1

        Path(split_info_path).parent.mkdir(parents=True, exist_ok=True)
        Path(split_info_path).write_text(json.dumps(split_info, indent=2))
        return tile_idx

    # ── Stage 2: Infer ────────────────────────────────────────────────

    def infer(self, context, metrics) -> None:
        """
        GPU 推理: 对每个 tile 做语义分割，输出 PNG mask。

        输入: tiles/ + metadata/manifest.json
        输出: infer/masks/ + status/READY_FOR_POSTPROCESS
        """
        algo_cfg = context.section("algorithm")
        infer_cfg = context.section("infer")

        checkpoint_path = self._get_checkpoint_path(context)
        if not checkpoint_path or not Path(checkpoint_path).exists():
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}. "
                "Set GREENHOUSE_SEGMENTATION_CKPT env var or specify "
                "algorithm.checkpoint in job.json."
            )

        cuda_id = int(infer_cfg.get("cuda_id", infer_cfg.get("device", "0")))
        masks_dir = context.artifacts.masks_dir
        masks_dir.mkdir(parents=True, exist_ok=True)

        # 加载模型
        model, device, image_size = _get_or_load_model(checkpoint_path, cuda_id)

        # 获取 tile 列表
        manifest = load_manifest(context.artifacts.manifest)
        tiles_dir = Path(context.artifacts.tiles_dir)
        tile_files = sorted(
            [p for p in tiles_dir.iterdir() if p.suffix in (".tif", ".tiff", ".png")]
        )
        tile_count = len(tile_files)

        # 推理
        started = time.time()
        mask_count = 0
        for tf in tile_files:
            mask_path = masks_dir / f"{tf.stem}.png"
            _predict_tile(model, device, image_size, tf, mask_path)
            mask_count += 1

        infer_seconds = time.time() - started
        tile_fps = round(tile_count / infer_seconds, 4) if infer_seconds > 0 else None

        metrics.values.update({
            "checkpoint": str(checkpoint_path),
            "cuda_id": str(cuda_id),
            "image_size": image_size,
            "tile_count": tile_count,
            "mask_count": mask_count,
            "gpu_infer_seconds": round(infer_seconds, 3),
            "tile_fps": tile_fps,
            "model_miou": 0.9388,
            "model_params": "94.8M",
        })

    # ── Stage 3: Postprocess ──────────────────────────────────────────

    def postprocess(self, context, metrics) -> None:
        """
        CPU 后处理: mask PNGs → SHP 矢量 + 属性表。

        输入: infer/masks/ + metadata/split_info.json
        输出: post/result.shp + status/DONE
        """
        post_cfg = context.section("postprocess")
        category_info = self._get_category_info(context)
        output_shp = Path(post_cfg.get("output_shp") or context.artifacts.result_shp)

        masks_dir = context.artifacts.masks_dir
        split_info_path = context.artifacts.split_info

        # mask → SHP
        feature_count = 0
        try:
            from cztools import tif_tools as tt
            tt.mask_2_shapefile(
                mask_dir=str(masks_dir),
                split_info_path=str(split_info_path),
                output_shp=str(output_shp),
                category_info=category_info,
            )
            from cztools import mask_tools as mt
            feature_count = mt.fix_shp_class_names(str(output_shp), category_info)
        except ImportError:
            feature_count = self._mask_to_shp_rasterio(
                masks_dir,
                split_info_path,
                output_shp,
                category_info,
                context.source_tif,
            )

        # 可选: 合并小面
        merged_output = None
        merge_cfg = post_cfg.get("merge_small_polygon") or {}
        if merge_cfg.get("enabled"):
            threshold = int(merge_cfg.get("threshold", 50))
            merged_output = output_shp.with_name(f"{output_shp.stem}_msp{output_shp.suffix}")
            try:
                from cztools import mask_tools as mt
                mt.merge_small_areas(
                    str(output_shp), str(merged_output),
                    threshold=threshold,
                    thread_num=int(merge_cfg.get("threads", 16)),
                )
            except ImportError:
                pass

        # 保存 categories.json
        cat_path = context.artifacts.post_dir / "categories.json"
        cat_path.parent.mkdir(parents=True, exist_ok=True)
        cat_path.write_text(json.dumps(category_info, ensure_ascii=False, indent=2), encoding="utf-8")

        metrics.values.update({
            "masks_dir": str(masks_dir),
            "split_info": str(split_info_path),
            "output_shp": str(output_shp),
            "feature_count": feature_count,
            "category_count": len(category_info),
            "categories": str(cat_path),
            "merged_output": str(merged_output) if merged_output else None,
        })

    def _mask_to_shp_rasterio(
        self,
        masks_dir,
        split_info_path,
        output_shp,
        category_info,
        source_tif,
    ):
        """回退方案: rasterio + geopandas 矢量化."""
        try:
            import rasterio
            from rasterio import features
            from rasterio.windows import Window, transform as window_transform
            import fiona
            from shapely.geometry import mapping, shape
            from shapely.ops import unary_union
        except ImportError:
            raise ImportError("Need rasterio + fiona + shapely for postprocessing.")

        split_info = json.loads(Path(split_info_path).read_text())
        masks_dir = Path(masks_dir)
        with rasterio.open(source_tif) as source:
            source_transform = source.transform
            source_crs = source.crs

        all_features = []
        for tile_info in split_info.get("tiles", []):
            mask_path = masks_dir / tile_info["filename"].replace(".tif", ".png")
            if not mask_path.exists():
                continue

            with rasterio.open(str(mask_path)) as src:
                mask = src.read(1)
            tile_transform = window_transform(
                Window(
                    int(tile_info.get("x", 0)),
                    int(tile_info.get("y", 0)),
                    mask.shape[1],
                    mask.shape[0],
                ),
                source_transform,
            )

            for cls_info in category_info:
                cls_id = cls_info["id"]
                if cls_id == 0:
                    continue
                cls_mask = (mask == cls_id).astype(np.uint8)
                if cls_mask.sum() == 0:
                    continue

                for geom, value in features.shapes(cls_mask, mask=cls_mask, transform=tile_transform):
                    if value == 1:
                        all_features.append({
                            "geometry": shape(geom),
                            "class_id": cls_id,
                            "class_name": cls_info["name"],
                        })

        output_shp.parent.mkdir(parents=True, exist_ok=True)
        schema = {
            "geometry": "Polygon",
            "properties": {"class_id": "int", "class_name": "str:80"},
        }
        options = {
            "driver": "ESRI Shapefile",
            "schema": schema,
            "encoding": "UTF-8",
        }
        if source_crs is not None:
            options["crs_wkt"] = source_crs.to_wkt()

        grouped = {}
        for item in all_features:
            grouped.setdefault(
                (int(item["class_id"]), str(item["class_name"])), []
            ).append(item["geometry"])

        feature_count = 0
        with fiona.open(str(output_shp), "w", **options) as sink:
            for (class_id, class_name), geometries in grouped.items():
                dissolved = unary_union(geometries)
                parts = (
                    list(dissolved.geoms)
                    if dissolved.geom_type == "MultiPolygon"
                    else [dissolved]
                )
                for polygon in parts:
                    if polygon.is_empty:
                        continue
                    sink.write(
                        {
                            "geometry": mapping(polygon),
                            "properties": {
                                "class_id": class_id,
                                "class_name": class_name,
                            },
                        }
                    )
                    feature_count += 1
        return feature_count


# ── 注册算法 (框架加载时自动执行) ──────────────────────────────────────
if _FRAMEWORK_AVAILABLE:
    register_algorithm(
        "greenhouse_seg",
        GreenhouseSegAlgorithm,
    )
