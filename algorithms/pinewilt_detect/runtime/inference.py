"""YOLOv11 model loading and batch inference for pine wilt detection.

Includes letterbox preprocessing for consistent detection of small
dead trees in high-resolution aerial imagery.
"""

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO
from ultralytics.utils import nms


def load_model(model_path: str, device: str = "0"):
    """Load YOLO model and move to specified device."""
    model = YOLO(str(model_path))
    dev = str(device)
    if dev.isdigit() and torch.cuda.is_available():
        dev = f"cuda:{dev}"
    elif not torch.cuda.is_available():
        dev = "cpu"
    model.model.to(dev)
    model.model.eval()
    return model


def letterbox_rgb(image: np.ndarray, size: int) -> tuple:
    """Resize and pad image to square target size."""
    height, width = image.shape[:2]
    gain = min(size / height, size / width)
    new_w = int(round(width * gain))
    new_h = int(round(height * gain))
    resized = Image.fromarray(image).resize((new_w, new_h), Image.BILINEAR)
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    pad_x = int(round((size - new_w) / 2 - 0.1))
    pad_y = int(round((size - new_h) / 2 - 0.1))
    canvas.paste(resized, (pad_x, pad_y))
    return np.asarray(canvas, dtype=np.uint8), gain, pad_x, pad_y


def scale_letterbox_boxes(boxes: np.ndarray, gain: float, pad_x: int, pad_y: int,
                          original_shape: tuple) -> np.ndarray:
    """Map boxes from letterbox space back to original image coordinates."""
    boxes[:, [0, 2]] -= pad_x
    boxes[:, [1, 3]] -= pad_y
    boxes[:, :4] /= gain
    h, w = original_shape[:2]
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
    return boxes


def predict_tiles(model, tiles: list[dict], conf: float = 0.25,
                  iou: float = 0.45, max_det: int = 300,
                  imgsz: int = 640, device: str = "0"):
    """Run YOLOv11 letterbox inference on a batch of tiles."""
    if not tiles:
        return []

    names = getattr(model, "names", None) or getattr(model.model, "names", {})
    tensors = []
    meta = []
    for tile in tiles:
        image = tile["image"]
        if image.shape[2] == 4:
            image = image[:, :, :3]
        padded, gain, pad_x, pad_y = letterbox_rgb(image, imgsz)
        tensor = torch.tensor(
            np.ascontiguousarray(padded.transpose(2, 0, 1)).copy(),
            dtype=torch.float32,
        ) / 255.0
        tensors.append(tensor)
        meta.append((image.shape, gain, pad_x, pad_y))

    device_obj = next(model.model.parameters()).device
    images = torch.stack(tensors, dim=0).to(device_obj)
    with torch.inference_mode():
        preds = model.model(images)
    results = nms.non_max_suppression(
        preds, conf, iou, max_det=max_det, nc=0,
        end2end=getattr(model.model, "end2end", False),
    )

    detections = []
    for tile, result, (original_shape, gain, pad_x, pad_y) in zip(tiles, results, meta):
        if result is None or len(result) == 0:
            continue
        boxes = result[:, :4].detach().cpu().numpy()
        boxes = scale_letterbox_boxes(boxes, gain, pad_x, pad_y, original_shape)
        confs = result[:, 4].detach().cpu().numpy()
        cls_ids = result[:, 5].detach().cpu().numpy().astype(int)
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

    return detections
