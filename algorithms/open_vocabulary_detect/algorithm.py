"""Three-stage LAE-DINO open-vocabulary object detection adapter."""

from __future__ import annotations

import json
import os
from pathlib import Path

from ht_infer.algorithms.base import Algorithm
from ht_infer.algorithms.open_vocabulary_detect.categories import CATEGORY_INFO
from ht_infer.core.context import JobContext
from ht_infer.core.metrics import StageMetrics
from ht_infer.core.registry import register_algorithm
from ht_infer.io.manifest import build_tile_manifest, load_manifest

ALGORITHM_NAME = "open_vocabulary_detect"


def _require_file(value, field: str) -> Path:
    path = Path(str(value or "")).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"{field} does not exist: {path}")
    return path


def _read_split_info(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        "source_width": int(payload.get("source_width", 0)),
        "source_height": int(payload.get("source_height", 0)),
        "tile_size": int(payload.get("tile_size", 0)),
        "tile_slide": int(payload.get("tile_slide", 0)),
    }


class OpenVocabularyDetectAlgorithm(Algorithm):
    """LAE-DINO open-vocabulary object detection for remote sensing.

    Supports text-driven zero-shot detection on optical remote sensing images.
    Categories are specified at runtime via the ``texts`` config field
    (e.g. ``"airplane . ship . vehicle . bridge"``).

    Backend: LAE-DINO (Swin-T) on mmdetection, fine-tuned on DIOR / DOTAv2.
    """

    name = ALGORITHM_NAME

    def preprocess(self, context: JobContext, metrics: StageMetrics) -> None:
        """Split large TIF into fixed-size tiles."""
        import rasterio
        import numpy as np
        from rasterio.windows import Window

        tiling = context.section("tiling")
        size = int(tiling.get("size", 1024))
        slide = int(tiling.get("slide", 800))

        source = Path(context.source_tif)
        if not source.is_file():
            raise FileNotFoundError(f"Source TIF not found: {source}")

        tiles_dir = context.artifacts.tiles_dir
        tiles_dir.mkdir(parents=True, exist_ok=True)
        for old in tiles_dir.glob(f"{context.file_base_name}*"):
            old.unlink()

        records = []
        with rasterio.open(source) as ds:
            h, w = ds.height, ds.width
            for y in range(0, h, slide):
                for x in range(0, w, slide):
                    x2 = min(x + size, w)
                    y2 = min(y + size, h)
                    x1 = max(0, x2 - size)
                    y1 = max(0, y2 - size)
                    win = Window(x1, y1, x2 - x1, y2 - y1)
                    arr = ds.read(window=win, boundless=True, fill_value=0)
                    if tiling.get("filter_zero", True) and not np.any(arr):
                        continue
                    tile_id = f"{context.file_base_name}{x1}_{y1}"
                    tile_path = tiles_dir / f"{tile_id}.tif"
                    profile = ds.profile.copy()
                    profile.update(
                        width=x2 - x1, height=y2 - y1,
                        transform=ds.window_transform(win),
                    )
                    with rasterio.open(tile_path, "w", **profile) as dst:
                        dst.write(arr)
                    records.append({
                        "id": tile_id, "file_name": tile_path.name,
                        "path": str(tile_path), "left": int(x1), "top": int(y1),
                        "width": int(x2 - x1), "height": int(y2 - y1),
                    })

        split_payload = {
            "version": 1, "source_tif": str(source),
            "source_width": w, "source_height": h,
            "tile_size": int(size), "tile_slide": int(slide),
            "crs": ds.crs.to_string() if ds.crs else None,
            "tiles": records,
        }
        context.artifacts.split_info.parent.mkdir(parents=True, exist_ok=True)
        context.artifacts.split_info.write_text(
            json.dumps(split_payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        manifest = build_tile_manifest(tiles_dir, context.artifacts.manifest)
        if int(manifest["tile_count"]) < 1:
            raise RuntimeError("preprocess generated no non-empty tiles")

        split_meta = _read_split_info(context.artifacts.split_info)
        metrics.values.update({
            "source_tif": str(source),
            "tile_count": int(manifest["tile_count"]),
            "tile_size": split_meta["tile_size"],
            "tile_slide": split_meta["tile_slide"],
            "tiles_dir": str(tiles_dir),
        })

    def infer(self, context: JobContext, metrics: StageMetrics) -> None:
        """GPU inference: run LAE-DINO on every tile with text prompts."""
        from ht_infer.algorithms.open_vocabulary_detect.runtime.inference import (
            run_tile_inference,
        )

        algorithm = context.section("algorithm")
        infer = context.section("infer")

        project_root = (
            algorithm.get("project_root")
            or os.getenv("LAE_DINO_PROJECT_ROOT")
            or os.getcwd()
        )
        config_rel = algorithm.get("config", "")
        if not config_rel:
            raise ValueError("algorithm.config is required (mmdetection config path)")
        config_path = str(Path(project_root) / config_rel)

        checkpoint = (
            algorithm.get("checkpoint")
            or os.getenv("LAE_DINO_CHECKPOINT")
        )
        if not checkpoint:
            raise ValueError("algorithm.checkpoint or LAE_DINO_CHECKPOINT is required")
        checkpoint_path = str(Path(checkpoint).expanduser())

        texts = str(infer.get("texts", "airplane . ship . vehicle . bridge"))
        if not texts.strip():
            raise ValueError("infer.texts is required (e.g. 'airplane . ship')")

        # Add project root to path so mmdet config imports work
        import sys
        if str(project_root) not in sys.path:
            sys.path.insert(0, str(project_root))

        result = run_tile_inference(
            tiles_dir=str(context.artifacts.tiles_dir),
            raw_dir=str(context.artifacts.raw_dir),
            config_path=config_path,
            checkpoint_path=checkpoint_path,
            texts=texts,
            cuda_id=infer.get("cuda_id", "0"),
            score_thr=float(infer.get("score_thr", 0.3)),
            nms_thr=float(infer.get("nms_thr", 0.5)),
            tile_size=int(context.section("tiling").get("size", 1024)),
            tile_slide=int(context.section("tiling").get("slide", 800)),
        )
        metrics.values.update(result)

    def postprocess(self, context: JobContext, metrics: StageMetrics) -> None:
        """CPU postprocess: merge tile detections, NMS, export Shapefile."""
        from ht_infer.algorithms.open_vocabulary_detect.runtime.inference import (
            class_aware_nms,
        )
        from ht_infer.algorithms.open_vocabulary_detect.runtime.geo_export import (
            export_detections_to_shapefile,
        )

        post_cfg = context.section("postprocess")
        manifest = load_manifest(context.artifacts.manifest)

        output = Path(
            post_cfg.get("output_shp") or context.artifacts.result_shp
        ).expanduser().resolve()

        # Collect detections from all tiles
        all_boxes = []
        all_scores = []
        all_labels = []
        raw_dir = context.artifacts.raw_dir

        for tile in manifest["tiles"]:
            tile_json = raw_dir / f"{tile['id']}.json"
            if not tile_json.is_file():
                continue
            data = json.loads(tile_json.read_text(encoding="utf-8"))
            for det in data.get("detections", []):
                all_boxes.append(det["bbox"])
                all_scores.append(det["score"])
                all_labels.append(det["label"])

        # Global class-aware NMS
        nms_iou = float(post_cfg.get("nms_iou", 0.5))
        if all_boxes:
            keep = class_aware_nms(all_boxes, all_scores, all_labels, nms_iou)
            final_boxes = [all_boxes[i] for i in keep]
            final_scores = [all_scores[i] for i in keep]
            final_labels = [all_labels[i] for i in keep]
        else:
            final_boxes, final_scores, final_labels = [], [], []

        # Export Shapefile
        shp_path, coord_mode = export_detections_to_shapefile(
            str(context.source_tif), str(output),
            final_boxes, final_scores, final_labels,
        )

        metrics.values.update({
            "raw_detection_count": len(all_boxes),
            "feature_count": len(final_boxes),
            "output_shp": shp_path,
            "coordinate_mode": coord_mode,
            "nms_iou": nms_iou,
        })


register_algorithm(ALGORITHM_NAME, OpenVocabularyDetectAlgorithm)
