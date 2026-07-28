"""YOLO model loading and batch inference for drug crop detection."""

import numpy as np
from PIL import Image
from ultralytics import YOLO


def load_model(model_path: str, device: str = "0"):
    """Load YOLO model and move to specified device."""
    model = YOLO(str(model_path))
    dev = str(device)
    if dev.isdigit():
        dev = f"cuda:{dev}"
    elif dev == "cpu" or dev == "auto":
        pass
    model.model.to(dev)
    model.model.eval()
    return model


def predict_tiles(model, tiles: list[dict], conf: float = 0.3,
                  imgsz: int = 640, device: str = "0"):
    """Run YOLO inference on a batch of tiles.

    Args:
        model: YOLO model instance.
        tiles: list of dicts with keys: image (np.ndarray HWC), tile_id, x_off, y_off.
        conf: confidence threshold.
        imgsz: inference image size.
        device: device string.

    Returns:
        list of detection dicts with global pixel coordinates.
    """
    if not tiles:
        return []

    names = getattr(model, "names", None) or getattr(model.model, "names", {})
    detections = []

    for tile in tiles:
        image = tile["image"]  # HWC numpy array
        if image.shape[2] == 4:
            image = image[:, :, :3]
        pil_img = Image.fromarray(image)

        results = model.predict(
            pil_img, device=device, imgsz=imgsz,
            conf=conf, verbose=False,
        )
        for r in results:
            if r.boxes is None:
                continue
            boxes = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()
            cls_ids = r.boxes.cls.cpu().numpy().astype(int)

            x_off = tile["x_off"]
            y_off = tile["y_off"]
            for box, conf_val, cls_id in zip(boxes, confs, cls_ids):
                detections.append({
                    "cls_id": int(cls_id) + 1,  # offset: 0=background
                    "cls_name": str(names.get(int(cls_id), cls_id)),
                    "conf": float(conf_val),
                    "x1_pix": float(box[0] + x_off),
                    "y1_pix": float(box[1] + y_off),
                    "x2_pix": float(box[2] + x_off),
                    "y2_pix": float(box[3] + y_off),
                    "tile_id": int(tile["tile_id"]),
                })

    return detections
