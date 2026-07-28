"""SM3Det GPU inference and geospatial detection postprocessing.

Provides the adapter layer between ht_infer three-stage pipeline and the
:class:`UnifiedRSDetectionEngine`. The engine is imported either from an
external *project_root* (which must contain ``engine.py`` and ``SM3Det/``)
or from the bundled runtime inside the algorithm package.
"""

from __future__ import annotations

import base64
import json
import math
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple


# ── mask serialization ──────────────────────────────────────────────────

def encode_mask(mask) -> Dict[str, Any]:
    import numpy as np

    array = np.asarray(mask, dtype=np.uint8)
    if array.ndim != 2:
        raise ValueError(f"instance mask must be 2-D, got {array.shape}")
    packed = np.packbits(array.reshape(-1), bitorder="little")
    return {
        "encoding": "packbits-base64",
        "shape": [int(array.shape[0]), int(array.shape[1])],
        "data": base64.b64encode(packed.tobytes()).decode("ascii"),
    }


def decode_mask(payload: Dict[str, Any]):
    import numpy as np

    if payload.get("encoding") != "packbits-base64":
        raise ValueError(f"unsupported mask encoding: {payload.get('encoding')}")
    height, width = map(int, payload["shape"])
    packed = np.frombuffer(
        base64.b64decode(payload["data"]), dtype=np.uint8
    )
    bits = np.unpackbits(packed, bitorder="little")
    return bits[: height * width].reshape(height, width).astype(bool)


# ── engine import helper ────────────────────────────────────────────────

def _import_engine(project_root: str | Path | None):
    """Import ``EngineConfig`` and ``UnifiedRSDetectionEngine``.

    Priority:
    1. *project_root* directory (added to ``sys.path`` temporarily).
    2. Bundled runtime inside the algorithm package.
    """
    if project_root is not None:
        project = Path(project_root).expanduser().resolve()
        if (project / "engine.py").is_file():
            if str(project) not in sys.path:
                sys.path.insert(0, str(project))
            from engine import (  # type: ignore[import-not-found]
                EngineConfig,
                UnifiedRSDetectionEngine,
            )
            return EngineConfig, UnifiedRSDetectionEngine

    # Fallback: bundled engine in the algorithm runtime directory.
    from ht_infer.algorithms.UniRS_detect.runtime.engine import (  # type: ignore[import-not-found]
        EngineConfig,
        UnifiedRSDetectionEngine,
    )
    return EngineConfig, UnifiedRSDetectionEngine


# ── detection serialization ─────────────────────────────────────────────

def _serialize_detection(detection) -> Dict[str, Any]:
    payload = {
        "bbox_hbb": [float(value) for value in detection.bbox_hbb],
        "bbox_obb": (
            [float(value) for value in detection.bbox_obb]
            if detection.bbox_obb is not None
            else None
        ),
        "class_name": detection.class_name,
        "class_id": int(detection.class_id),
        "score": float(detection.score),
        "modality": detection.modality,
    }
    if detection.mask is not None:
        payload["mask"] = encode_mask(detection.mask)
    return payload


# ── tile inference ──────────────────────────────────────────────────────

def run_tile_inference(
    *,
    project_root,
    checkpoint,
    manifest,
    raw_dir,
    masks_dir,
    cuda_id="0",
    modality="optical",
    tasks=None,
    score_threshold=0.3,
    mask_threshold=0.5,
    max_masks=100,
    profile="official",
) -> Dict[str, Any]:
    """Load one SM3Det checkpoint once and infer every manifest tile."""
    EngineConfig, UnifiedRSDetectionEngine = _import_engine(project_root)

    checkpoint_path = Path(checkpoint).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")

    device = str(cuda_id)
    if device.isdigit():
        device = f"cuda:{device}"

    config = EngineConfig(
        profile=profile,
        device=device,
        score_threshold=float(score_threshold),
        mask_threshold=float(mask_threshold),
        max_masks=int(max_masks),
        sm3det_checkpoint=checkpoint_path,
    )
    engine = UnifiedRSDetectionEngine(config)
    engine.load_models()  # Model loading excluded from GPU throughput timing

    destination = Path(raw_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    for old_result in destination.glob("*.json"):
        old_result.unlink()

    mask_destination = Path(masks_dir).expanduser().resolve()
    mask_destination.mkdir(parents=True, exist_ok=True)
    for old_mask in mask_destination.glob("*.png"):
        old_mask.unlink()

    started = time.time()
    detection_count = 0
    instance_mask_count = 0
    latency_ms = []

    for tile in manifest["tiles"]:
        import numpy as np
        from PIL import Image

        result = engine.detect(
            tile["path"],
            modality=modality,
            tasks=tasks,
            score_threshold=float(score_threshold),
        )
        detections = [
            _serialize_detection(detection)
            for detection in result.detections
        ]
        detection_count += len(detections)
        instance_mask_count += sum(
            "mask" in detection for detection in detections
        )
        latency_ms.append(float(result.inference_time_ms))

        output = destination / f"{tile['id']}.json"
        output.write_text(
            json.dumps(
                {
                    "tile_id": tile["id"],
                    "tile_path": tile["path"],
                    "image_shape": list(result.image_shape),
                    "modality": result.modality,
                    "inference_time_ms": result.inference_time_ms,
                    "detections": detections,
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )

        # Distributed-stage contract: exactly one PNG for every manifest tile.
        # 0 is background; 1..N are per-tile instance indices. SAR/HBB-only
        # tiles intentionally produce an all-zero audit PNG.
        instance_map = np.zeros(result.image_shape, dtype=np.uint16)
        for instance_id, detection in enumerate(detections, start=1):
            mask_payload = detection.get("mask")
            if mask_payload is None:
                continue
            mask = decode_mask(mask_payload)
            if mask.shape != tuple(result.image_shape):
                raise ValueError(
                    f"mask shape mismatch for {tile['id']}: "
                    f"{mask.shape} != {tuple(result.image_shape)}"
                )
            instance_map[mask] = instance_id
        Image.fromarray(instance_map).save(
            mask_destination / f"{tile['id']}.png"
        )

    infer_seconds = time.time() - started
    raw_count = len(list(destination.glob("*.json")))
    mask_count = len(list(mask_destination.glob("*.png")))
    expected = int(manifest["tile_count"])
    if raw_count != expected:
        raise RuntimeError(
            f"raw result count does not match manifest: {raw_count} != {expected}"
        )
    if mask_count != expected:
        raise RuntimeError(
            f"mask PNG count does not match manifest: {mask_count} != {expected}"
        )
    return {
        "tile_count": expected,
        "raw_count": raw_count,
        "mask_count": mask_count,
        "detection_count": detection_count,
        "instance_mask_count": instance_mask_count,
        "masks_dir": str(mask_destination),
        "gpu_infer_seconds": round(infer_seconds, 6),
        "tile_fps": round(expected / infer_seconds, 6)
        if infer_seconds > 0
        else None,
        "mean_model_latency_ms": (
            round(sum(latency_ms) / len(latency_ms), 6)
            if latency_ms
            else None
        ),
    }


# ── tile offset helpers ─────────────────────────────────────────────────

def _offset_from_name(name: str) -> Tuple[int, int] | None:
    match = re.search(r"__(\d+)___(\d+)", name)
    if match:
        return int(match.group(1)), int(match.group(2))
    return None


def load_tile_offsets(split_info_path) -> Dict[str, Tuple[int, int]]:
    payload = json.loads(
        Path(split_info_path).read_text(encoding="utf-8")
    )
    candidates = payload.get("tiles") or payload.get("images") or []
    if isinstance(candidates, dict):
        candidates = list(candidates.values())
    offsets: Dict[str, Tuple[int, int]] = {}
    for item in candidates:
        if not isinstance(item, dict):
            continue
        name = str(
            item.get("id")
            or item.get("file_name")
            or item.get("filename")
            or Path(str(item.get("path") or "")).stem
        )
        name = Path(name).stem
        left = next(
            (
                item[key]
                for key in ("left", "x", "xoff", "offset_x", "start_x")
                if key in item
            ),
            None,
        )
        top = next(
            (
                item[key]
                for key in ("top", "y", "yoff", "offset_y", "start_y")
                if key in item
            ),
            None,
        )
        if left is not None and top is not None:
            offsets[name] = (int(left), int(top))
    return offsets


# ── NMS ─────────────────────────────────────────────────────────────────

def _box_iou(first: Sequence[float], second: Sequence[float]) -> float:
    left, top = max(first[0], second[0]), max(first[1], second[1])
    right, bottom = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    first_area = max(0.0, first[2] - first[0]) * max(
        0.0, first[3] - first[1]
    )
    second_area = max(0.0, second[2] - second[0]) * max(
        0.0, second[3] - second[1]
    )
    union = first_area + second_area - intersection
    return intersection / union if union else 0.0


def class_aware_nms(
    detections: Iterable[Dict[str, Any]], iou_threshold: float
) -> List[Dict[str, Any]]:
    grouped = defaultdict(list)
    for detection in detections:
        grouped[(detection["modality"], detection["class_id"])].append(
            detection
        )
    kept = []
    for group in grouped.values():
        pending = sorted(group, key=lambda item: item["score"], reverse=True)
        while pending:
            selected = pending.pop(0)
            kept.append(selected)
            pending = [
                candidate
                for candidate in pending
                if _box_iou(selected["bbox_hbb"], candidate["bbox_hbb"])
                <= iou_threshold
            ]
    return sorted(kept, key=lambda item: item["score"], reverse=True)


# ── geometry conversion ─────────────────────────────────────────────────

def _obb_polygon(obb: Sequence[float]):
    center_x, center_y, width, height, theta = map(float, obb[:5])
    cosine, sine = math.cos(theta), math.sin(theta)
    points = []
    for local_x, local_y in (
        (-width / 2, -height / 2),
        (width / 2, -height / 2),
        (width / 2, height / 2),
        (-width / 2, height / 2),
    ):
        points.append(
            [
                center_x + local_x * cosine - local_y * sine,
                center_y + local_x * sine + local_y * cosine,
            ]
        )
    points.append(points[0])
    return [points]


def _hbb_polygon(hbb: Sequence[float]):
    left, top, right, bottom = map(float, hbb[:4])
    return [[
        [left, top],
        [right, top],
        [right, bottom],
        [left, bottom],
        [left, top],
    ]]


def _mask_polygons(mask_payload, left: int, top: int):
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise RuntimeError(
            "opencv-python and numpy are required for mask vectorization"
        ) from exc
    mask = decode_mask(mask_payload).astype(np.uint8)
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    polygons = []
    for contour in contours:
        if len(contour) < 3:
            continue
        ring = [
            [float(point[0][0] + left), float(point[0][1] + top)]
            for point in contour
        ]
        if ring[0] != ring[-1]:
            ring.append(ring[0])
        if len(ring) >= 4:
            polygons.append([ring])
    return polygons


# ── geospatial utilities ────────────────────────────────────────────────

def _load_geo_reference(source_tif):
    try:
        import rasterio
    except ImportError:
        return None, None
    with rasterio.open(source_tif) as dataset:
        transform = dataset.transform
        crs = dataset.crs.to_string() if dataset.crs else None
    return transform, crs


def _pixel_to_world(polygons, transform):
    if transform is None:
        return polygons
    transformed = []
    for polygon in polygons:
        rings = []
        for ring in polygon:
            rings.append(
                [
                    list(transform * (float(point[0]), float(point[1])))
                    for point in ring
                ]
            )
        transformed.append(rings)
    return transformed


# ── vector output ───────────────────────────────────────────────────────

def _write_vector(features, output_path: Path, crs: str | None):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    collection = {
        "type": "FeatureCollection",
        "features": features,
    }
    if crs:
        collection["crs"] = {
            "type": "name",
            "properties": {"name": crs},
        }
    if output_path.suffix.lower() in {".json", ".geojson"}:
        output_path.write_text(
            json.dumps(collection, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return
    if output_path.suffix.lower() != ".shp":
        raise ValueError("output vector must use .shp, .json or .geojson")
    try:
        import shapefile
    except ImportError as exc:
        raise RuntimeError(
            "pyshp is required for Shapefile output"
        ) from exc
    writer = shapefile.Writer(
        str(output_path),
        shapeType=shapefile.POLYGON,
        encoding="utf-8",
    )
    writer.field("class_id", "N", decimal=0)
    writer.field("class_name", "C", size=80)
    writer.field("score", "F", size=12, decimal=6)
    writer.field("modality", "C", size=24)
    writer.field("tile_id", "C", size=100)
    for feature in features:
        properties = feature["properties"]
        writer.poly(feature["geometry"]["coordinates"])
        writer.record(
            int(properties["class_id"]),
            str(properties["class_name"]),
            float(properties["score"]),
            str(properties["modality"]),
            str(properties["tile_id"]),
        )
    writer.close()
    if crs:
        try:
            import rasterio

            wkt = rasterio.crs.CRS.from_string(crs).to_wkt()
            output_path.with_suffix(".prj").write_text(
                wkt + "\n", encoding="utf-8"
            )
        except (ImportError, ValueError):
            pass


# ── merge tile results ──────────────────────────────────────────────────

def merge_tile_results(
    *,
    manifest,
    split_info,
    raw_dir,
    source_tif,
    output_path,
    remain_ids=None,
    nms_iou=0.3,
) -> Dict[str, Any]:
    """Merge per-tile JSON detections into a georeferenced vector file.

    Offsets each tile's detections into the large-image coordinate system,
    runs class-aware NMS, converts detection boxes/masks to polygons, and
    writes Shapefile or GeoJSON output with CRS from the source raster.
    """
    offsets = load_tile_offsets(split_info)
    allowed = None if remain_ids is None else {int(item) for item in remain_ids}
    detections = []
    raw_root = Path(raw_dir)
    for tile in manifest["tiles"]:
        tile_id = str(tile["id"])
        offset = offsets.get(tile_id) or _offset_from_name(tile_id)
        if offset is None:
            raise ValueError(f"missing tile offset for {tile_id}")
        left, top = offset
        payload = json.loads(
            (raw_root / f"{tile_id}.json").read_text(encoding="utf-8")
        )
        for detection in payload.get("detections", []):
            if allowed is not None and int(detection["class_id"]) not in allowed:
                continue
            item = dict(detection)
            item["tile_id"] = tile_id
            item["tile_left"] = left
            item["tile_top"] = top
            item["bbox_hbb"] = [
                float(item["bbox_hbb"][0]) + left,
                float(item["bbox_hbb"][1]) + top,
                float(item["bbox_hbb"][2]) + left,
                float(item["bbox_hbb"][3]) + top,
            ]
            if item.get("bbox_obb"):
                item["bbox_obb"] = list(map(float, item["bbox_obb"]))
                item["bbox_obb"][0] += left
                item["bbox_obb"][1] += top
            detections.append(item)
    detections = class_aware_nms(detections, float(nms_iou))

    features = []
    transform, crs = _load_geo_reference(source_tif)
    mask_feature_count = 0
    for detection in detections:
        if detection.get("mask"):
            polygons = _mask_polygons(
                detection["mask"],
                detection["tile_left"],
                detection["tile_top"],
            )
            mask_feature_count += len(polygons)
        elif detection.get("bbox_obb"):
            polygons = [_obb_polygon(detection["bbox_obb"])]
        else:
            polygons = [_hbb_polygon(detection["bbox_hbb"])]
        polygons = _pixel_to_world(polygons, transform)
        for polygon in polygons:
            features.append(
                {
                    "type": "Feature",
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": polygon,
                    },
                    "properties": {
                        "class_id": int(detection["class_id"]),
                        "class_name": detection["class_name"],
                        "score": round(float(detection["score"]), 6),
                        "modality": detection["modality"],
                        "tile_id": detection["tile_id"],
                    },
                }
            )
    destination = Path(output_path).expanduser().resolve()
    _write_vector(features, destination, crs)
    return {
        "raw_detection_count": len(detections),
        "feature_count": len(features),
        "mask_feature_count": mask_feature_count,
        "output_vector": str(destination),
        "crs": crs,
    }
