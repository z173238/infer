"""Independent multi-scale geospatial YOLO bridge detection algorithm."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from pathlib import Path
from queue import Empty
from typing import Any, Dict, List, Tuple

from ht_infer.algorithms.base import Algorithm
from ht_infer.core.context import JobContext
from ht_infer.core.metrics import StageMetrics
from ht_infer.core.registry import register_algorithm


WindowTuple = Tuple[int, int, int, int, int, int]


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _require_file(value: Any, field_name: str) -> Path:
    if value is None or not str(value).strip():
        raise ValueError(f"缺少 {field_name}")
    path = Path(str(value)).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{field_name} 不存在: {path}")
    return path


def _parse_gpu_ids(value: Any) -> List[str]:
    if isinstance(value, (list, tuple)):
        result = [str(item).strip() for item in value if str(item).strip()]
    else:
        text = str(value if value is not None else "0").strip()
        result = [item.strip() for item in text.split(",") if item.strip()]
    if not result:
        raise ValueError("infer.gpu_ids/cuda_id 至少需要一个设备")
    return result


def _pixel_size_meters(src: Any) -> Tuple[float, float]:
    import numpy as np

    transform = src.transform
    raw_x = abs(float(transform.a))
    raw_y = abs(float(transform.e))
    if (src.crs is not None and src.crs.is_geographic) or raw_x < 0.1:
        _, center_lat = transform * (src.width / 2.0, src.height / 2.0)
        px_x = raw_x * (111320.0 * max(abs(np.cos(np.radians(center_lat))), 1e-6))
        px_y = raw_y * 111320.0
    else:
        px_x, px_y = raw_x, raw_y
    if px_x <= 0 or px_y <= 0:
        raise ValueError(f"无效像元分辨率: x={px_x}, y={px_y}")
    return px_x, px_y


def _valid_thumbnail(src: Any, max_dim: int) -> Any:
    import cv2
    import numpy as np
    from rasterio.enums import Resampling

    scale = min(1.0, float(max_dim) / max(src.width, src.height))
    target_w = max(1, int(round(src.width * scale)))
    target_h = max(1, int(round(src.height * scale)))
    thumbnail = src.read(
        out_shape=(src.count, target_h, target_w),
        resampling=Resampling.nearest,
    )
    valid = np.any(thumbnail > 0, axis=0).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    return cv2.dilate(valid, kernel, iterations=2)


def _window_is_valid(
    mask: Any,
    full_width: int,
    full_height: int,
    window: WindowTuple,
    minimum_ratio: float,
) -> bool:
    import numpy as np

    col, row, _, _, actual_w, actual_h = window
    mask_h, mask_w = mask.shape
    x0 = min(max(0, int(col * mask_w / full_width)), mask_w - 1)
    y0 = min(max(0, int(row * mask_h / full_height)), mask_h - 1)
    width = max(1, int(actual_w * mask_w / full_width))
    height = max(1, int(actual_h * mask_h / full_height))
    roi = mask[y0 : y0 + height, x0 : x0 + width]
    return bool(roi.size and float(np.mean(roi > 0)) > minimum_ratio)


def _to_model_image(tile_data: Any, output_size: int) -> Any:
    import cv2
    import numpy as np

    if tile_data.dtype == np.uint16:
        tile_data = (tile_data / 256).astype(np.uint8)
    elif tile_data.dtype != np.uint8:
        tile_data = np.nan_to_num(tile_data, nan=0.0, posinf=255.0, neginf=0.0)
        tile_data = np.clip(tile_data, 0, 255).astype(np.uint8)

    if tile_data.shape[0] >= 3:
        tile_data = tile_data[:3]
    elif tile_data.shape[0] == 2:
        tile_data = np.concatenate([tile_data, tile_data[:1]], axis=0)
    else:
        tile_data = np.repeat(tile_data[:1], 3, axis=0)

    image = np.transpose(tile_data, (1, 2, 0))[:, :, ::-1]
    return cv2.resize(image, (output_size, output_size))


def _gpu_worker(
    gpu_id: str,
    task_queue: Any,
    output_queue: Any,
    tif_path: str,
    checkpoint: str,
    model_size: int,
    confidence: float,
) -> None:
    """Worker entrypoint; imports CUDA libraries only after device isolation."""
    try:
        if gpu_id.lower() != "cpu":
            os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id

        import rasterio
        from rasterio.windows import Window
        from ultralytics import YOLO

        device: Any = "cpu" if gpu_id.lower() == "cpu" else 0
        model = YOLO(checkpoint)
        with rasterio.open(tif_path) as src:
            transform = src.transform
            while True:
                payload = task_queue.get()
                if payload is None:
                    break
                batch_id, batch_windows = payload
                images = []
                metadata = []
                for values in batch_windows:
                    col, row, win_w, win_h, actual_w, actual_h = values
                    data = src.read(window=Window(col, row, actual_w, actual_h))
                    if actual_w < win_w or actual_h < win_h:
                        import numpy as np

                        padded = np.zeros((data.shape[0], win_h, win_w), dtype=data.dtype)
                        padded[:, :actual_h, :actual_w] = data
                        data = padded
                    images.append(_to_model_image(data, model_size))
                    metadata.append(values)

                predictions = model.predict(
                    images,
                    imgsz=model_size,
                    conf=confidence,
                    iou=0.5,
                    verbose=False,
                    device=device,
                )
                detections: List[List[float]] = []
                for values, prediction in zip(metadata, predictions):
                    col, row, win_w, win_h, _, _ = values
                    scale_x = win_w / float(model_size)
                    scale_y = win_h / float(model_size)
                    rows = prediction.boxes.data.detach().cpu().tolist()
                    for xmin, ymin, xmax, ymax, score, class_id in rows:
                        abs_xmin = xmin * scale_x + col + 0.5
                        abs_ymin = ymin * scale_y + row + 0.5
                        abs_xmax = xmax * scale_x + col + 0.5
                        abs_ymax = ymax * scale_y + row + 0.5
                        upper_left = transform * (abs_xmin, abs_ymin)
                        lower_right = transform * (abs_xmax, abs_ymax)
                        detections.append(
                            [
                                min(upper_left[0], lower_right[0]),
                                min(upper_left[1], lower_right[1]),
                                max(upper_left[0], lower_right[0]),
                                max(upper_left[1], lower_right[1]),
                                float(score),
                                int(class_id),
                            ]
                        )
                output_queue.put({"batch_id": batch_id, "detections": detections})
    except BaseException as exc:
        output_queue.put(
            {
                "worker_error": f"{type(exc).__name__}: {exc}",
                "gpu_id": gpu_id,
            }
        )


def _nms_numpy(detections: Any, threshold: float) -> Any:
    import numpy as np

    if len(detections) == 0:
        return detections
    kept: List[int] = []
    for class_id in np.unique(detections[:, 5]):
        indices = np.where(detections[:, 5] == class_id)[0]
        order = indices[np.argsort(detections[indices, 4])[::-1]]
        while order.size:
            current = int(order[0])
            kept.append(current)
            if order.size == 1:
                break
            rest = order[1:]
            xx1 = np.maximum(detections[current, 0], detections[rest, 0])
            yy1 = np.maximum(detections[current, 1], detections[rest, 1])
            xx2 = np.minimum(detections[current, 2], detections[rest, 2])
            yy2 = np.minimum(detections[current, 3], detections[rest, 3])
            intersection = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
            current_area = max(
                0.0,
                (detections[current, 2] - detections[current, 0])
                * (detections[current, 3] - detections[current, 1]),
            )
            rest_area = np.maximum(
                0.0,
                (detections[rest, 2] - detections[rest, 0])
                * (detections[rest, 3] - detections[rest, 1]),
            )
            union = current_area + rest_area - intersection
            iou = np.divide(
                intersection,
                union,
                out=np.zeros_like(intersection),
                where=union > 0,
            )
            order = rest[iou <= threshold]
    return detections[np.asarray(kept, dtype=np.int64)]


def _classwise_nms(detections: Any, threshold: float) -> Any:
    import numpy as np

    if len(detections) == 0:
        return np.empty((0, 6), dtype=np.float64)
    try:
        import torch
        import torchvision

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        tensor = torch.as_tensor(detections, dtype=torch.float32, device=device)
        kept = []
        for class_id in torch.unique(tensor[:, 5]):
            class_indices = torch.where(tensor[:, 5] == class_id)[0]
            local = torchvision.ops.nms(
                tensor[class_indices, :4],
                tensor[class_indices, 4],
                threshold,
            )
            kept.extend(class_indices[local].tolist())
        return np.asarray(detections)[kept]
    except Exception:
        return _nms_numpy(np.asarray(detections), threshold)


class BridgeDetectAlgorithm(Algorithm):
    """Bridge detector preserving the original Detect_bridge.py inference policy."""

    name = "bridge_detect"
    checkpoint_env = "BRIDGE_DETECT_CKPT"
    category_name = "桥梁"
    supercategory = "桥梁检测"
    color = (0, 255, 0)

    def _checkpoint(self, context: JobContext) -> Path:
        algorithm_cfg = context.section("algorithm")
        return _require_file(
            algorithm_cfg.get("checkpoint") or os.environ.get(self.checkpoint_env),
            f"algorithm.checkpoint 或环境变量 {self.checkpoint_env}",
        )

    @staticmethod
    def _windows_path(context: JobContext) -> Path:
        return context.artifacts.metadata_dir / "detection_windows.npz"

    @staticmethod
    def _raw_path(context: JobContext) -> Path:
        return context.artifacts.raw_dir / "detections.npz"

    def preprocess(self, context: JobContext, metrics: StageMetrics) -> None:
        import numpy as np
        import rasterio

        source = _require_file(context.source_tif, "input.tif")
        tiling = context.section("tiling")
        fov_values = tiling.get("fov_pyramid_m", [300.0, 500.0, 1000.0])
        fov_pyramid = [float(item) for item in fov_values]
        overlap_m = float(tiling.get("overlap_m", 150.0))
        mask_max_dim = int(tiling.get("mask_max_dim", 2048))
        minimum_ratio = float(tiling.get("valid_ratio", 0.05))
        minimum_pixels = int(tiling.get("min_window_pixels", 100))

        windows: List[WindowTuple] = []
        skipped = 0
        with rasterio.open(source) as src:
            pixel_x, pixel_y = _pixel_size_meters(src)
            valid_mask = _valid_thumbnail(src, mask_max_dim)
            valid_ratio = float(np.mean(valid_mask > 0))
            for fov_m in fov_pyramid:
                win_w = int(fov_m / pixel_x)
                win_h = int(fov_m / pixel_y)
                overlap_x = int(overlap_m / pixel_x)
                overlap_y = int(overlap_m / pixel_y)
                if win_w <= 10 or win_h <= 10:
                    continue
                step_x = max(1, win_w - overlap_x)
                step_y = max(1, win_h - overlap_y)
                for row in range(0, src.height, step_y):
                    for col in range(0, src.width, step_x):
                        actual_w = min(win_w, src.width - col)
                        actual_h = min(win_h, src.height - row)
                        window = (col, row, win_w, win_h, actual_w, actual_h)
                        if actual_w < minimum_pixels or actual_h < minimum_pixels:
                            skipped += 1
                        elif _window_is_valid(
                            valid_mask,
                            src.width,
                            src.height,
                            window,
                            minimum_ratio,
                        ):
                            windows.append(window)
                        else:
                            skipped += 1

        windows_path = self._windows_path(context)
        windows_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            windows_path,
            windows=np.asarray(windows, dtype=np.int64).reshape((-1, 6)),
        )
        manifest = {
            "job_type": "geospatial_object_detection",
            "algorithm": self.name,
            "tile_count": len(windows),
            "tiles_file": str(windows_path),
            "source_tif": str(source),
        }
        _write_json(context.artifacts.manifest, manifest)
        metrics.values.update(
            {
                "source_tif": str(source),
                "manifest": str(context.artifacts.manifest),
                "windows_file": str(windows_path),
                "tile_count": len(windows),
                "skipped_window_count": skipped,
                "source_valid_ratio": round(valid_ratio, 6),
                "fov_pyramid_m": fov_pyramid,
                "overlap_m": overlap_m,
            }
        )
    def infer(self, context: JobContext, metrics: StageMetrics) -> None:
        import numpy as np

        source = _require_file(context.source_tif, "input.tif")
        checkpoint = self._checkpoint(context)
        infer_cfg = context.section("infer")
        tiling_cfg = context.section("tiling")
        gpu_ids = _parse_gpu_ids(
            infer_cfg.get("gpu_ids", infer_cfg.get("cuda_id", "0"))
        )
        batch_size = int(infer_cfg.get("batch_size", 40))
        if batch_size <= 0:
            raise ValueError("infer.batch_size 必须大于 0")
        model_size = int(tiling_cfg.get("size", 1280))
        confidence = float(infer_cfg.get("conf_threshold", 0.3))
        windows = np.load(self._windows_path(context), allow_pickle=False)["windows"]
        batches = [
            windows[index : index + batch_size].tolist()
            for index in range(0, len(windows), batch_size)
        ]

        detections: List[List[float]] = []
        started = time.time()
        if batches:
            spawn = mp.get_context("spawn")
            task_queue = spawn.Queue(maxsize=max(2, len(gpu_ids) * 2))
            output_queue = spawn.Queue()
            workers = [
                spawn.Process(
                    target=_gpu_worker,
                    args=(
                        gpu_id,
                        task_queue,
                        output_queue,
                        str(source),
                        str(checkpoint),
                        model_size,
                        confidence,
                    ),
                )
                for gpu_id in gpu_ids
            ]
            for worker in workers:
                worker.start()

            next_batch = 0
            in_flight = 0
            completed = 0
            capacity = max(1, len(gpu_ids) * 2)
            succeeded = False
            try:
                while completed < len(batches):
                    while next_batch < len(batches) and in_flight < capacity:
                        task_queue.put((next_batch, batches[next_batch]))
                        next_batch += 1
                        in_flight += 1
                    try:
                        result = output_queue.get(timeout=5)
                    except Empty:
                        dead = [
                            worker.exitcode
                            for worker in workers
                            if not worker.is_alive() and worker.exitcode not in (None, 0)
                        ]
                        if dead:
                            raise RuntimeError(f"YOLO GPU worker 异常退出: {dead}")
                        continue
                    if result.get("worker_error"):
                        raise RuntimeError(
                            f"GPU {result.get('gpu_id')} 推理失败: {result['worker_error']}"
                        )
                    detections.extend(result.get("detections") or [])
                    completed += 1
                    in_flight -= 1
                succeeded = True
            finally:
                if succeeded:
                    for _ in workers:
                        task_queue.put(None)
                    for worker in workers:
                        worker.join(timeout=30)
                for worker in workers:
                    if not succeeded or worker.is_alive():
                        worker.terminate()
                        worker.join(timeout=5)
                task_queue.close()
                output_queue.close()

        elapsed = time.time() - started
        raw_path = self._raw_path(context)
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            raw_path,
            detections=np.asarray(detections, dtype=np.float64).reshape((-1, 6)),
        )
        metrics.values.update(
            {
                "checkpoint": str(checkpoint),
                "cuda_ids": gpu_ids,
                "batch_size": batch_size,
                "batch_count": len(batches),
                "tile_count": len(windows),
                "raw_detection_count": len(detections),
                "raw_detections": str(raw_path),
                "gpu_infer_seconds": round(elapsed, 6),
                "tile_fps": round(len(windows) / elapsed, 6) if elapsed > 0 else None,
            }
        )

    def _write_shapefile(
        self,
        source_tif: Path,
        output_shp: Path,
        detections: Any,
    ) -> None:
        import fiona
        import rasterio
        from shapely.geometry import box, mapping

        output_shp.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(source_tif) as src:
            crs = src.crs
        schema = {
            "geometry": "Polygon",
            "properties": {
                "conf": "float",
                "class_id": "int",
                "class_name": "str:80",
            },
        }
        options: Dict[str, Any] = {
            "driver": "ESRI Shapefile",
            "schema": schema,
            "encoding": "UTF-8",
        }
        if crs is not None:
            options["crs_wkt"] = crs.to_wkt()
        with fiona.open(output_shp, "w", **options) as sink:
            for item in detections:
                sink.write(
                    {
                        "geometry": mapping(
                            box(item[0], item[1], item[2], item[3])
                        ),
                        "properties": {
                            "conf": float(item[4]),
                            "class_id": int(item[5]),
                            "class_name": self.category_name,
                        },
                    }
                )

    def postprocess(self, context: JobContext, metrics: StageMetrics) -> None:
        import numpy as np

        source = _require_file(context.source_tif, "input.tif")
        post_cfg = context.section("postprocess")
        raw = np.load(self._raw_path(context), allow_pickle=False)["detections"]
        nms_threshold = float(post_cfg.get("iou_threshold", 0.15))
        cleaned = _classwise_nms(raw, nms_threshold)
        output_shp = Path(
            post_cfg.get("output_shp") or context.artifacts.result_shp
        ).expanduser()
        self._write_shapefile(source, output_shp, cleaned)

        category_path = context.artifacts.post_dir / "categories.json"
        _write_json(
            category_path,
            {
                "categories": [
                    {
                        "id": 0,
                        "name": self.category_name,
                        "supercategory": self.supercategory,
                        "color": list(self.color),
                    }
                ]
            },
        )
        metrics.values.update(
            {
                "raw_detection_count": int(len(raw)),
                "detection_count": int(len(cleaned)),
                "iou_threshold": nms_threshold,
                "output_shp": str(output_shp),
                "categories": str(category_path),
            }
        )


register_algorithm(BridgeDetectAlgorithm.name, BridgeDetectAlgorithm)
