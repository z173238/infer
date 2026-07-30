"""LAE-DINO open-vocabulary tile inference engine."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List


def _import_mmdet():
    """Lazy import mmdet dependencies (heavy, only needed at inference time)."""
    import cv2
    import numpy as np
    import torch
    from mmengine.config import Config
    from mmdet.registry import MODELS as MMDET_MODELS
    from mmengine.registry import MODELS as MMENGINE_MODELS
    from mmdet.structures import DetDataSample
    import mmdet.models  # noqa: registers LAE-DINO

    # Register mmdet data preprocessors in mmengine's MODELS registry
    for _name in [
        "DetDataPreprocessor", "MultiBranchDataPreprocessor",
        "BoxInstDataPreprocessor", "ReIDDataPreprocessor",
        "TrackDataPreprocessor",
    ]:
        if _name in MMDET_MODELS.module_dict:
            MMENGINE_MODELS.register_module(
                name=_name, module=MMDET_MODELS.get(_name), force=True
            )

    return cv2, np, torch, Config, MMDET_MODELS, DetDataSample


def _nms(boxes, scores, iou_threshold):
    if len(boxes) == 0:
        return []
    np = __import__("numpy")
    boxes = np.array(boxes)
    scores = np.array(scores)
    x1, y1 = boxes[:, 0], boxes[:, 1]
    x2, y2 = boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0, xx2 - xx1)
        h = np.maximum(0, yy2 - yy1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[1:][iou < iou_threshold]
    return keep


def class_aware_nms(boxes, scores, labels, iou_threshold):
    """Run NMS independently for each open-vocabulary class."""
    np = __import__("numpy")
    labels_array = np.asarray(labels)
    keep = []
    for label in dict.fromkeys(labels):
        class_indices = np.flatnonzero(labels_array == label)
        class_keep = _nms(
            [boxes[i] for i in class_indices],
            [scores[i] for i in class_indices],
            iou_threshold,
        )
        keep.extend(class_indices[class_keep].tolist())
    return sorted(keep, key=lambda index: scores[index], reverse=True)


def run_tile_inference(
    *,
    tiles_dir: str,
    raw_dir: str,
    config_path: str,
    checkpoint_path: str,
    texts: str,
    cuda_id: str = "0",
    score_thr: float = 0.3,
    nms_thr: float = 0.5,
    tile_size: int = 1024,
    tile_slide: int = 800,
) -> Dict[str, Any]:
    """Run LAE-DINO on every tile and write per-tile JSON detections."""
    cv2, np, torch, Config, MMDET_MODELS, DetDataSample = _import_mmdet()

    device = f"cuda:{cuda_id}" if cuda_id.isdigit() else cuda_id

    # Ensure offline BERT loading
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    # Load model
    cfg = Config.fromfile(config_path)
    lang_model_name = cfg.model.language_model.name
    if lang_model_name.startswith(".."):
        config_file_dir = os.path.dirname(os.path.abspath(config_path))
        mmdet_lae_dir = os.path.dirname(os.path.dirname(config_file_dir))
        resolved = os.path.normpath(os.path.join(mmdet_lae_dir, lang_model_name))
        cfg.model.language_model.name = resolved

    model = MMDET_MODELS.build(cfg.model)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = checkpoint.get("state_dict", checkpoint)
    model.load_state_dict(state_dict, strict=False)
    model = model.to(device)
    model.eval()

    tiles_path = Path(tiles_dir)
    raw_path = Path(raw_dir)
    raw_path.mkdir(parents=True, exist_ok=True)

    tile_files = sorted(tiles_path.glob("*.tif")) + sorted(tiles_path.glob("*.png"))
    if not tile_files:
        tile_files = sorted(tiles_path.glob("*"))
        tile_files = [f for f in tile_files if f.suffix.lower() in {".tif", ".tiff", ".png", ".jpg"}]

    tile_count = len(tile_files)
    overlap = tile_size - tile_slide
    if overlap < 0:
        overlap = 0

    mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
    std = np.array([58.395, 57.12, 57.375], dtype=np.float32)

    detection_count = 0

    for idx, tile_path in enumerate(tile_files):
        img = cv2.imread(str(tile_path))
        if img is None:
            continue
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]

        # Resize keeping max 1333
        scale = 1333.0 / max(h, w)
        new_h, new_w = int(h * scale), int(w * scale)
        img_resized = cv2.resize(img_rgb, (new_w, new_h))
        img_norm = (img_resized.astype(np.float32) - mean) / std
        img_tensor = torch.from_numpy(img_norm).permute(2, 0, 1).unsqueeze(0).to(device)

        data_sample = DetDataSample()
        data_sample.text = texts
        data_sample.custom_entities = True
        data_sample.set_metainfo({
            "img_shape": (new_h, new_w),
            "ori_shape": (h, w),
            "scale_factor": (new_w / w, new_h / h),
            "batch_input_shape": (new_h, new_w),
            "img_path": str(tile_path),
        })

        with torch.no_grad():
            results = model.predict(img_tensor, [data_sample], rescale=True)

        detections = []
        pred = results[0].pred_instances
        if len(pred) > 0:
            scores_arr = pred.scores.cpu().numpy()
            bboxes = pred.bboxes.cpu().numpy()
            label_names = pred.label_names

            keep = scores_arr >= score_thr
            for i in range(len(scores_arr)):
                if not keep[i]:
                    continue
                detections.append({
                    "bbox": bboxes[i].tolist(),
                    "score": float(scores_arr[i]),
                    "label": label_names[i],
                })
            detection_count += len(detections)

        result = {
            "tile_id": str(tile_path.stem),
            "tile_path": str(tile_path),
            "tile_shape": [h, w],
            "detections": detections,
        }
        (raw_path / f"{tile_path.stem}.json").write_text(
            json.dumps(result, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    return {
        "tile_count": tile_count,
        "detection_count": detection_count,
        "config": str(config_path),
        "checkpoint": str(checkpoint_path),
        "texts": texts,
        "score_thr": score_thr,
        "nms_thr": nms_thr,
    }
