"""YOLO model loading and batch inference for PV panel detection."""

import os
import tempfile

import numpy as np
from PIL import Image
from ultralytics import YOLO


def load_model(model_path: str, device: str = "0"):
    """Load YOLO model and move to specified device."""
    model = YOLO(str(model_path))
    dev = str(device)
    if dev.isdigit():
        dev = f"cuda:{dev}"
    model.model.to(dev)
    model.model.eval()
    return model


def predict_tiles(model, tiles: list[dict], conf: float = 0.25,
                  iou: float = 0.45, max_det: int = 500,
                  imgsz: int = 640, device: str = "0"):
    """Run YOLO batch inference on tiles.

    Uses temp PNG files for ultralytics batch predict API.
    """
    if not tiles:
        return []

    names = getattr(model, "names", None) or getattr(model.model, "names", {})
    detections = []
    tmp_dir = tempfile.mkdtemp()
    path_map = {}

    for i, tile in enumerate(tiles):
        image = tile["image"]
        if image.shape[2] == 4:
            image = image[:, :, :3]
        tmp_path = os.path.join(tmp_dir, f"tile_{i:05d}.png")
        Image.fromarray(image).save(tmp_path)
        path_map[tmp_path] = tile

    batch_paths = sorted(path_map.keys())
    if not batch_paths:
        return []

    results = model.predict(
        source=batch_paths, save=False, conf=conf, iou=iou,
        device=device, imgsz=imgsz, verbose=False,
    )
    for i, r in enumerate(results):
        if r.boxes is None or len(r.boxes) == 0:
            continue
        tile = path_map[batch_paths[i]]
        boxes = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        cls_ids = r.boxes.cls.cpu().numpy().astype(int)
        x_off = tile["x_off"]
        y_off = tile["y_off"]
        for box, conf_val, cls_id in zip(boxes, confs, cls_ids):
            detections.append({
                "cls_id": int(cls_id) + 1,
                "cls_name": str(names.get(int(cls_id), cls_id)),
                "conf": float(conf_val),
                "x1_pix": float(box[0] + x_off),
                "y1_pix": float(box[1] + y_off),
                "x2_pix": float(box[2] + x_off),
                "y2_pix": float(box[3] + y_off),
                "tile_id": int(tile["tile_id"]),
            })

    import shutil
    shutil.rmtree(tmp_dir, ignore_errors=True)

    return detections
