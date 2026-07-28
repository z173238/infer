"""Three-stage YOLO inference adapter for solar panel defect detection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ht_infer.algorithms.base import Algorithm
from ht_infer.core.context import JobContext
from ht_infer.core.metrics import StageMetrics
from ht_infer.core.registry import register_algorithm


def _require_file(value: Any, field: str) -> Path:
    path = Path(str(value or "")).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"{field} does not exist: {path}")
    return path


class SolarPanelDetectAlgorithm(Algorithm):
    """YOLO-based solar panel defect detection."""

    name = "solarpanel_detect"

    def preprocess(self, context: JobContext, metrics: StageMetrics) -> None:
        import rasterio

        from ht_infer.algorithms.solarpanel_detect.runtime.tiling import get_tile_records

        source = _require_file(context.source_tif, "input.tif")
        cfg = context.section("tiling")
        size = int(cfg.get("size", 640))
        overlap = int(cfg.get("overlap", 160))
        with rasterio.open(source) as dataset:
            records = get_tile_records(dataset, size, overlap)
            metadata = {
                "source_tif": str(source),
                "width": dataset.width,
                "height": dataset.height,
                "tile_size": size,
                "overlap": overlap,
                "tiles": records,
            }
        context.artifacts.split_info.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        context.artifacts.manifest.write_text(
            json.dumps({"algorithm": self.name, "tile_count": len(records)}, indent=2) + "\n",
            encoding="utf-8",
        )
        metrics.values.update({"source_tif": str(source), "tile_count": len(records), "tile_size": size})

    def infer(self, context: JobContext, metrics: StageMetrics) -> None:
        import rasterio

        from ht_infer.algorithms.solarpanel_detect.runtime.inference import load_model, predict_tiles
        from ht_infer.algorithms.solarpanel_detect.runtime.tiling import read_tile

        source = _require_file(context.source_tif, "input.tif")
        checkpoint = _require_file(context.section("algorithm").get("checkpoint"), "algorithm.checkpoint")
        metadata = json.loads(context.artifacts.split_info.read_text(encoding="utf-8"))
        cfg = context.section("infer")
        device = str(cfg.get("device", cfg.get("cuda_id", "0")))
        model = load_model(str(checkpoint), device)
        raw: list[dict[str, Any]] = []
        records = metadata["tiles"]
        with rasterio.open(source) as dataset:
            for start in range(0, len(records), max(1, int(cfg.get("batch_size", 128)))):
                tiles = []
                for record in records[start : start + max(1, int(cfg.get("batch_size", 128)))]:
                    image = read_tile(dataset, record["x_off"], record["y_off"], metadata["tile_size"])
                    if image is not None:
                        tiles.append({**record, "image": image})
                raw.extend(predict_tiles(
                    model, tiles, conf=float(cfg.get("conf_threshold", 0.25)),
                    iou=float(cfg.get("iou_threshold", 0.45)),
                    max_det=int(cfg.get("max_det", 500)), imgsz=int(cfg.get("imgsz", metadata["tile_size"])),
                    device=device,
                ))
        raw_path = context.artifacts.raw_dir / "detections.json"
        raw_path.write_text(json.dumps(raw, ensure_ascii=False) + "\n", encoding="utf-8")
        metrics.values.update({"checkpoint": str(checkpoint), "tile_count": len(records), "raw_detection_count": len(raw)})

    def postprocess(self, context: JobContext, metrics: StageMetrics) -> None:
        import rasterio

        from ht_infer.algorithms.solarpanel_detect.runtime.postprocess import add_detection_geometries, save_shapefile

        source = _require_file(context.source_tif, "input.tif")
        raw_path = context.artifacts.raw_dir / "detections.json"
        if not raw_path.is_file():
            raise FileNotFoundError(f"Missing inference artifact: {raw_path}")
        detections = json.loads(raw_path.read_text(encoding="utf-8"))
        output = Path(context.section("postprocess").get("output_shp") or context.artifacts.result_shp)
        output.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(source) as dataset:
            features = add_detection_geometries(detections, dataset.transform)
            count = save_shapefile(
                features, str(output), dataset.crs,
                float(context.section("postprocess").get("merge_iou", 0.45)),
            )
        metrics.values.update({"raw_detection_count": len(detections), "feature_count": count, "output_shp": str(output)})


register_algorithm(SolarPanelDetectAlgorithm.name, SolarPanelDetectAlgorithm)
