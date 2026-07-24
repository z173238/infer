"""Unified optical/SAR remote-sensing detection engine.

The default profile uses one SM3Det checkpoint for optical OBB/masks and SAR
HBB. A legacy SAM fallback remains optional for old checkpoints, but a trained
``OrientedMaskRoIHead`` checkpoint is the intended instance-mask path.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
import warnings
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
from PIL import Image, ImageDraw


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_SM3DET_ROOT = PROJECT_ROOT / "SM3Det"
DEFAULT_SM3DET_CHECKPOINT = (
    PROJECT_ROOT / "SM3Det_weights/ckpt/SM3Det_convnext_t/iter_33468.pth"
)
DEFAULT_DIOR_CONFIG = PROJECT_ROOT / "training_configs/sm3det_dior_finetune.py"
DEFAULT_DIOR_CHECKPOINT = PROJECT_ROOT / "work_dirs/sm3det_dior/epoch_6.pth"

SM3DET_CLASSES_26 = [
    "ship", "aircraft", "car", "tank", "bridge", "harbor",
    "small-vehicle", "large-vehicle", "plane", "ship", "harbor",
    "tennis-court", "soccer-ball-field", "ground-track-field",
    "baseball-diamond", "swimming-pool", "roundabout",
    "basketball-court", "storage-tank", "bridge", "helicopter",
    "car", "bus", "freight-car", "truck", "van",
]
SAR_CLASSES_6 = ["ship", "aircraft", "car", "tank", "bridge", "harbor"]
DIOR_CLASSES_20 = [
    "airplane", "airport", "baseballfield", "basketballcourt", "bridge",
    "chimney", "dam", "Expressway-Service-area",
    "Expressway-toll-station", "golffield", "groundtrackfield", "harbor",
    "overpass", "ship", "stadium", "storagetank", "tenniscourt",
    "trainstation", "vehicle", "windmill",
]

ImageInput = Union[np.ndarray, str, os.PathLike]


@dataclass
class EngineConfig:
    profile: str = "official"
    device: str = "cuda:0"
    input_size: int = 800
    score_threshold: float = 0.3
    mask_threshold: float = 0.5
    max_masks: int = 20
    sm3det_root: Path = DEFAULT_SM3DET_ROOT
    sm3det_checkpoint: Path = DEFAULT_SM3DET_CHECKPOINT
    dior_config: Path = DEFAULT_DIOR_CONFIG
    dior_checkpoint: Path = DEFAULT_DIOR_CHECKPOINT
    sam_checkpoint: Optional[Path] = None
    enable_sam: bool = False
    allow_large_images: bool = False

    def __post_init__(self) -> None:
        if self.profile not in {"official", "dior"}:
            raise ValueError("profile must be 'official' or 'dior'")
        if self.input_size <= 0:
            raise ValueError("input_size must be positive")
        for name in ("score_threshold", "mask_threshold"):
            value = getattr(self, name)
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1")
        for name in ("sm3det_root", "sm3det_checkpoint", "dior_config", "dior_checkpoint"):
            setattr(self, name, Path(getattr(self, name)).expanduser().resolve())
        if self.sam_checkpoint is not None:
            self.sam_checkpoint = Path(self.sam_checkpoint).expanduser().resolve()


@dataclass
class Detection:
    bbox_hbb: List[float]
    bbox_obb: Optional[List[float]] = None
    mask: Optional[np.ndarray] = field(default=None, repr=False)
    class_name: str = ""
    class_id: int = -1
    score: float = 0.0
    modality: str = "optical"

    def to_dict(self, include_mask: bool = False) -> dict:
        result = asdict(self)
        mask = result.pop("mask")
        if include_mask and mask is not None:
            result["mask"] = mask.astype(np.uint8).tolist()
        return result


@dataclass
class DetectionResult:
    detections: List[Detection] = field(default_factory=list)
    modality: str = "optical"
    inference_time_ms: float = 0.0
    image_shape: Tuple[int, int] = (0, 0)
    profile: str = "official"

    def to_dict(self, include_masks: bool = False) -> dict:
        return {
            "modality": self.modality,
            "profile": self.profile,
            "image_shape": list(self.image_shape),
            "inference_time_ms": self.inference_time_ms,
            "detections": [d.to_dict(include_masks) for d in self.detections],
        }


@dataclass(frozen=True)
class Transform:
    original_height: int
    original_width: int
    resized_height: int
    resized_width: int
    canvas_height: int
    canvas_width: int
    scale: float


def obb_to_hbb(obb: Sequence[float]) -> List[float]:
    """Return the axis-aligned bounds of ``[cx, cy, width, height, radians]``."""
    cx, cy, width, height, theta = map(float, obb[:5])
    cos_t, sin_t = abs(math.cos(theta)), abs(math.sin(theta))
    bound_w = width * cos_t + height * sin_t
    bound_h = width * sin_t + height * cos_t
    return [cx - bound_w / 2, cy - bound_h / 2, cx + bound_w / 2, cy + bound_h / 2]


def obb_corners(obb: Sequence[float]) -> List[Tuple[float, float]]:
    cx, cy, width, height, theta = map(float, obb[:5])
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    corners = []
    for local_x, local_y in (
        (-width / 2, -height / 2),
        (width / 2, -height / 2),
        (width / 2, height / 2),
        (-width / 2, height / 2),
    ):
        corners.append((cx + local_x * cos_t - local_y * sin_t,
                        cy + local_x * sin_t + local_y * cos_t))
    return corners


def hbb_iou(a: Sequence[float], b: Sequence[float]) -> float:
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def class_aware_nms(detections: Sequence[Detection], iou_threshold: float) -> List[Detection]:
    """Vectorized per-class HBB NMS suitable for thousands of tiled results."""
    kept: List[Detection] = []
    by_class: dict[str, List[Detection]] = {}
    for detection in detections:
        by_class.setdefault(detection.class_name, []).append(detection)
    for class_detections in by_class.values():
        boxes = np.asarray([item.bbox_hbb for item in class_detections], dtype=np.float32)
        scores = np.asarray([item.score for item in class_detections], dtype=np.float32)
        areas = np.maximum(0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0, boxes[:, 3] - boxes[:, 1])
        order = scores.argsort()[::-1]
        while order.size:
            current = int(order[0])
            kept.append(class_detections[current])
            if order.size == 1:
                break
            remaining = order[1:]
            left = np.maximum(boxes[current, 0], boxes[remaining, 0])
            top = np.maximum(boxes[current, 1], boxes[remaining, 1])
            right = np.minimum(boxes[current, 2], boxes[remaining, 2])
            bottom = np.minimum(boxes[current, 3], boxes[remaining, 3])
            intersection = np.maximum(0, right - left) * np.maximum(0, bottom - top)
            union = areas[current] + areas[remaining] - intersection
            ious = np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)
            order = remaining[ious <= iou_threshold]
    return sorted(kept, key=lambda item: item.score, reverse=True)


class UnifiedRSDetectionEngine:
    """SM3Det-based closed-set optical/SAR detection engine."""

    def __init__(self, config: Optional[EngineConfig] = None, **overrides: Any):
        if config is not None and overrides:
            raise ValueError("pass either config or keyword overrides, not both")
        self.config = config or EngineConfig(**overrides)
        self._torch = None
        self._joint_model = None
        self._dior_model = None
        self._sam = None
        self._sam_predictor = None
        self._loaded = False
        self._mean = np.array([123.675, 116.28, 103.53], dtype=np.float32)
        self._std = np.array([58.395, 57.12, 57.375], dtype=np.float32)

    def _import_runtime(self):
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("PyTorch is required for inference") from exc
        if self.config.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(f"device {self.config.device!r} requested but CUDA is unavailable")
        self._torch = torch
        root = str(self.config.sm3det_root)
        if root not in sys.path:
            sys.path.insert(0, root)

    @staticmethod
    def _require(path: Path, description: str) -> None:
        if not path.exists():
            raise FileNotFoundError(f"{description} not found: {path}")

    def load_models(self) -> None:
        if self._loaded:
            return
        self._require(self.config.sm3det_root, "SM3Det source tree")
        self._require(self.config.sm3det_checkpoint, "official SM3Det checkpoint")
        if self.config.profile == "dior":
            self._require(self.config.dior_config, "DIOR config")
            self._require(self.config.dior_checkpoint, "DIOR checkpoint")
        self._import_runtime()
        self._joint_model = self._load_joint_model()
        if self.config.profile == "dior":
            self._dior_model = self._load_dior_model()
        if self.config.enable_sam:
            self._sam, self._sam_predictor = self._load_sam()
        self._loaded = True

    def _safe_torch_load(self, path: Path) -> dict:
        try:
            return self._torch.load(str(path), map_location="cpu", weights_only=False)
        except TypeError:  # PyTorch < 2.6
            return self._torch.load(str(path), map_location="cpu")

    def _load_joint_model(self):
        from mmcv import Config
        from mmrotate.models.detectors.trisource_H1stage_R2stage_detector import TriSourceDetector

        checkpoint = self._safe_torch_load(self.config.sm3det_checkpoint)
        config_text = checkpoint.get("meta", {}).get("config")
        if not config_text:
            raise ValueError("official checkpoint does not contain meta.config")
        temp_name = None
        try:
            with tempfile.NamedTemporaryFile("w", suffix=".py", encoding="utf-8", delete=False) as handle:
                handle.write(config_text)
                temp_name = handle.name
            cfg = Config.fromfile(temp_name)
        finally:
            if temp_name:
                Path(temp_name).unlink(missing_ok=True)
        model = TriSourceDetector(
            backbone=cfg.model.backbone,
            neck=cfg.model.neck,
            sar_bbox_head=cfg.model.sar_bbox_head,
            sar_train_cfg=cfg.model.sar_train_cfg,
            sar_test_cfg=cfg.model.sar_test_cfg,
            rgb_rpn_head=cfg.model.rgb_rpn_head,
            rgb_roi_head=cfg.model.rgb_roi_head,
            rgb_train_cfg=cfg.model.rgb_train_cfg,
            rgb_test_cfg=cfg.model.rgb_test_cfg,
            ifr_rpn_head=cfg.model.ifr_rpn_head,
            ifr_roi_head=cfg.model.ifr_roi_head,
            ifr_train_cfg=cfg.model.ifr_train_cfg,
            ifr_test_cfg=cfg.model.ifr_test_cfg,
        )
        state_dict = checkpoint.get("state_dict", checkpoint)
        model.load_state_dict(state_dict, strict=False)
        return model.to(self.config.device).eval()

    def _load_dior_model(self):
        from mmcv import Config
        from mmcv.runner import load_checkpoint
        from mmdet.models import build_detector
        # Register the custom MoE backbone and MMRotate detectors before build.
        import mmrotate.models  # noqa: F401
        import mmrotate.models.backbones.convnext_moe  # noqa: F401

        cfg = Config.fromfile(str(self.config.dior_config))
        model = build_detector(cfg.model, test_cfg=cfg.get("test_cfg"))
        load_checkpoint(model, str(self.config.dior_checkpoint), map_location="cpu")
        model.CLASSES = tuple(DIOR_CLASSES_20)
        return model.to(self.config.device).eval()

    def _load_sam(self):
        try:
            from segment_anything import SamPredictor, sam_model_registry
        except ImportError as exc:
            raise RuntimeError("install segment-anything to enable mask generation") from exc
        checkpoint = self.config.sam_checkpoint
        if checkpoint is None:
            checkpoint = Path.home() / ".cache/torch/hub/checkpoints/sam_vit_b_01ec64.pth"
        self._require(checkpoint, "SAM ViT-B checkpoint")
        sam = sam_model_registry["vit_b"](checkpoint=str(checkpoint)).to(self.config.device).eval()
        return sam, SamPredictor(sam)

    @staticmethod
    def load_image(image: ImageInput, allow_large_images: bool = False) -> np.ndarray:
        if isinstance(image, (str, os.PathLike)):
            previous_limit = Image.MAX_IMAGE_PIXELS
            try:
                if allow_large_images:
                    Image.MAX_IMAGE_PIXELS = None
                with Image.open(image) as opened:
                    if opened.mode in {"L", "I", "I;16", "F"}:
                        return np.asarray(opened.convert("L"))
                    return np.asarray(opened.convert("RGB"))
            finally:
                Image.MAX_IMAGE_PIXELS = previous_limit
        array = np.asarray(image)
        if array.ndim not in {2, 3}:
            raise ValueError(f"expected HxW or HxWxC image, got shape {array.shape}")
        if array.ndim == 3 and array.shape[2] not in {1, 3, 4}:
            raise ValueError("only 1, 3, or 4 channel arrays are supported")
        if array.dtype != np.uint8:
            finite = np.nan_to_num(array.astype(np.float32))
            low, high = float(finite.min()), float(finite.max())
            if high > low:
                finite = (finite - low) * (255.0 / (high - low))
            array = np.clip(finite, 0, 255).astype(np.uint8)
        if array.ndim == 3 and array.shape[2] == 4:
            array = array[:, :, :3]
        return np.ascontiguousarray(array)

    @staticmethod
    def infer_modality(image: np.ndarray) -> str:
        if image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 1):
            return "sar"
        if image.ndim == 3 and image.shape[2] == 3:
            # Three identical channels are commonly used to store SAR imagery.
            if np.array_equal(image[:, :, 0], image[:, :, 1]) and np.array_equal(image[:, :, 1], image[:, :, 2]):
                warnings.warn("three identical channels detected; routing image as SAR", RuntimeWarning)
                return "sar"
            return "optical"
        raise ValueError("modality cannot be inferred; pass modality explicitly")

    def _preprocess(self, image: np.ndarray):
        if image.ndim == 2:
            image = np.repeat(image[:, :, None], 3, axis=2)
        elif image.shape[2] == 1:
            image = np.repeat(image, 3, axis=2)
        height, width = image.shape[:2]
        size = self.config.input_size
        scale = min(size / width, size / height)
        resized_width = max(1, min(size, int(round(width * scale))))
        resized_height = max(1, min(size, int(round(height * scale))))
        resized = np.asarray(
            Image.fromarray(image).resize((resized_width, resized_height), Image.Resampling.BILINEAR)
        )
        canvas = np.zeros((size, size, 3), dtype=np.uint8)
        canvas[:resized_height, :resized_width] = resized
        normalized = (canvas.astype(np.float32) - self._mean) / self._std
        tensor = (
            self._torch.from_numpy(normalized)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .float()
            .to(self.config.device)
        )
        transform = Transform(height, width, resized_height, resized_width, size, size, scale)
        metadata = {
            "filename": None,
            "ori_filename": None,
            "ori_shape": (height, width, 3),
            "img_shape": (resized_height, resized_width, 3),
            "pad_shape": (size, size, 3),
            "scale_factor": np.array([scale, scale, scale, scale], dtype=np.float32),
            "flip": False,
        }
        return tensor, transform, metadata

    def detect(
        self,
        image: ImageInput,
        modality: str = "auto",
        tasks: Optional[Sequence[str]] = None,
        score_threshold: Optional[float] = None,
    ) -> DetectionResult:
        self.load_models()
        array = self.load_image(image, self.config.allow_large_images)
        if modality == "auto":
            modality = self.infer_modality(array)
        if modality not in {"optical", "sar", "infrared"}:
            raise ValueError("modality must be 'auto', 'optical', 'sar', or 'infrared'")
        requested = set(tasks or (["hbb"] if modality == "sar" else ["obb"]))
        allowed = {"hbb"} if modality == "sar" else {"hbb", "obb"}
        if modality == "optical":
            allowed.add("mask")
        invalid = requested - allowed
        if invalid:
            raise ValueError(f"unsupported {modality} tasks: {sorted(invalid)}")
        threshold = self.config.score_threshold if score_threshold is None else score_threshold
        if not 0 <= threshold <= 1:
            raise ValueError("score_threshold must be between 0 and 1")
        started = time.perf_counter()
        if modality == "optical":
            detections = self._detect_optical(array, requested, threshold)
        elif modality == "infrared":
            detections = self._detect_infrared(array, requested, threshold)
        else:
            detections = self._detect_sar(array, threshold)
        if "mask" in requested:
            self._add_masks(array, detections)
        return DetectionResult(
            detections=detections,
            modality=modality,
            inference_time_ms=(time.perf_counter() - started) * 1000,
            image_shape=array.shape[:2],
            profile=self.config.profile,
        )

    def _detect_optical(self, image: np.ndarray, tasks: set, threshold: float) -> List[Detection]:
        tensor, transform, metadata = self._preprocess(image)
        model = self._dior_model if self.config.profile == "dior" else self._joint_model
        mask_results = None
        with self._torch.inference_mode():
            if self.config.profile == "dior":
                raw = model.simple_test(tensor, [metadata], rescale=False)
                class_results = raw[0]
                class_names = DIOR_CLASSES_20
            else:
                roi_head = model.rgb_roi_head
                native_mask_head = hasattr(roi_head, "mask_head")
                previous_with_mask = getattr(roi_head, "with_mask", False)
                roi_head.with_mask = native_mask_head and "mask" in tasks
                previous_max_per_img = roi_head.test_cfg.get("max_per_img", None)
                if roi_head.with_mask:
                    roi_head.test_cfg.max_per_img = self.config.max_masks
                try:
                    raw = model.simple_test(
                        tensor, [metadata], subdataset=[["rgb"]], rescale=False
                    )
                finally:
                    roi_head.with_mask = previous_with_mask
                    if previous_max_per_img is not None:
                        roi_head.test_cfg.max_per_img = previous_max_per_img
                result_item = raw[0]
                if isinstance(result_item, tuple):
                    class_results, mask_results = result_item
                else:
                    class_results = result_item
                class_names = SM3DET_CLASSES_26
        detections: List[Detection] = []
        for class_id, rows in enumerate(class_results):
            class_masks = mask_results[class_id] if mask_results is not None else []
            for row_index, row in enumerate(np.asarray(rows)):
                if len(row) < 6 or float(row[5]) < threshold:
                    continue
                cx, cy, width, height, theta = map(float, row[:5])
                obb = [cx / transform.scale, cy / transform.scale,
                       width / transform.scale, height / transform.scale, theta]
                hbb = self._clip_hbb(obb_to_hbb(obb), transform.original_width, transform.original_height)
                detection = Detection(
                    bbox_hbb=hbb,
                    bbox_obb=obb if "obb" in tasks else None,
                    class_name=class_names[class_id] if class_id < len(class_names) else f"class_{class_id}",
                    class_id=class_id,
                    score=min(max(float(row[5]), 0.0), 1.0),
                    modality="optical",
                )
                if row_index < len(class_masks):
                    detection.mask = self._restore_mask(
                        class_masks[row_index], transform
                    )
                detections.append(detection)
        return detections

    @staticmethod
    def _restore_mask(mask: np.ndarray, transform: Transform) -> np.ndarray:
        """Crop model padding and map a native mask to original pixels."""
        array = np.asarray(mask, dtype=np.uint8)
        if array.ndim != 2:
            raise ValueError(f"native mask must be 2-D, got {array.shape}")
        array = array[:transform.resized_height, :transform.resized_width]
        if array.shape != (transform.original_height, transform.original_width):
            array = np.asarray(
                Image.fromarray(array).resize(
                    (transform.original_width, transform.original_height),
                    Image.Resampling.NEAREST,
                )
            )
        return array.astype(bool)

    def _detect_sar(self, image: np.ndarray, threshold: float) -> List[Detection]:
        tensor, transform, metadata = self._preprocess(image)
        with self._torch.inference_mode():
            raw = self._joint_model.simple_test(
                tensor, [metadata], subdataset=[["sar"]], rescale=False
            )
        detections: List[Detection] = []
        for class_id, rows in enumerate(raw[0]):
            for row in np.asarray(rows):
                if len(row) < 5 or float(row[4]) < threshold:
                    continue
                hbb = [float(value) / transform.scale for value in row[:4]]
                detections.append(Detection(
                    bbox_hbb=self._clip_hbb(hbb, transform.original_width, transform.original_height),
                    class_name=SAR_CLASSES_6[class_id] if class_id < len(SAR_CLASSES_6) else f"class_{class_id}",
                    class_id=class_id,
                    score=min(max(float(row[4]), 0.0), 1.0),
                    modality="sar",
                ))
        return detections

    def _detect_infrared(self, image: np.ndarray, tasks: set, threshold: float) -> List[Detection]:
        tensor, transform, metadata = self._preprocess(image)
        with self._torch.inference_mode():
            raw = self._joint_model.simple_test(
                tensor, [metadata], subdataset=[["ifr"]], rescale=False
            )
        detections: List[Detection] = []
        for class_id, rows in enumerate(raw[0]):
            for row in np.asarray(rows):
                if len(row) < 6 or float(row[5]) < threshold:
                    continue
                cx, cy, width, height, theta = map(float, row[:5])
                obb = [cx / transform.scale, cy / transform.scale,
                       width / transform.scale, height / transform.scale, theta]
                detections.append(Detection(
                    bbox_hbb=self._clip_hbb(
                        obb_to_hbb(obb), transform.original_width, transform.original_height
                    ),
                    bbox_obb=obb if "obb" in tasks else None,
                    class_name=SM3DET_CLASSES_26[class_id] if class_id < len(SM3DET_CLASSES_26) else f"class_{class_id}",
                    class_id=class_id,
                    score=min(max(float(row[5]), 0.0), 1.0),
                    modality="infrared",
                ))
        return detections

    @staticmethod
    def _clip_hbb(box: Sequence[float], width: int, height: int) -> List[float]:
        return [
            min(max(float(box[0]), 0.0), float(width)),
            min(max(float(box[1]), 0.0), float(height)),
            min(max(float(box[2]), 0.0), float(width)),
            min(max(float(box[3]), 0.0), float(height)),
        ]

    def _add_masks(self, image: np.ndarray, detections: List[Detection]) -> None:
        if not detections:
            return
        if any(detection.mask is not None for detection in detections):
            return
        if not self.config.enable_sam or self._sam_predictor is None:
            raise RuntimeError(
                "mask task requested but this checkpoint has no trained native "
                "mask output; train/load the SM3Det iSAID mask checkpoint "
                "(legacy fallback: set enable_sam=True)"
            )
        rgb = image if image.ndim == 3 else np.repeat(image[:, :, None], 3, axis=2)
        candidates = sorted(
            (item for item in detections if item.score >= self.config.mask_threshold),
            key=lambda item: item.score,
            reverse=True,
        )[: self.config.max_masks]
        if not candidates:
            return
        self._sam_predictor.set_image(rgb)
        for detection in candidates:
            masks, _, _ = self._sam_predictor.predict(
                box=np.asarray(detection.bbox_hbb, dtype=np.float32),
                multimask_output=False,
            )
            if len(masks):
                detection.mask = masks[0].astype(bool)

    def detect_large(
        self,
        image: ImageInput,
        modality: str = "auto",
        tasks: Optional[Sequence[str]] = None,
        tile_size: int = 800,
        overlap: int = 200,
        nms_iou: float = 0.3,
        score_threshold: Optional[float] = None,
    ) -> DetectionResult:
        """Run tiled inference and merge tile detections in global pixel space."""
        if tile_size <= 0 or not 0 <= overlap < tile_size:
            raise ValueError("require tile_size > 0 and 0 <= overlap < tile_size")
        array = self.load_image(image, self.config.allow_large_images)
        if modality == "auto":
            modality = self.infer_modality(array)
        if tasks and "mask" in tasks:
            raise ValueError("large-image mask merging is not supported; use hbb/obb tasks")
        height, width = array.shape[:2]
        if height <= tile_size and width <= tile_size:
            return self.detect(array, modality, tasks, score_threshold)
        started = time.perf_counter()
        merged: List[Detection] = []
        stride = tile_size - overlap
        y_positions = self._tile_positions(height, tile_size, stride)
        x_positions = self._tile_positions(width, tile_size, stride)
        for top in y_positions:
            for left in x_positions:
                tile = array[top:min(top + tile_size, height), left:min(left + tile_size, width)]
                tile_result = self.detect(tile, modality, tasks, score_threshold)
                for detection in tile_result.detections:
                    detection.bbox_hbb[0] += left
                    detection.bbox_hbb[2] += left
                    detection.bbox_hbb[1] += top
                    detection.bbox_hbb[3] += top
                    if detection.bbox_obb is not None:
                        detection.bbox_obb[0] += left
                        detection.bbox_obb[1] += top
                    # Tile masks are intentionally omitted: merging full-resolution
                    # masks is expensive and should be explicitly implemented by callers.
                    detection.mask = None
                    merged.append(detection)
        merged = class_aware_nms(merged, nms_iou)
        return DetectionResult(
            detections=merged,
            modality=modality,
            inference_time_ms=(time.perf_counter() - started) * 1000,
            image_shape=(height, width),
            profile=self.config.profile,
        )

    @staticmethod
    def _tile_positions(length: int, tile_size: int, stride: int) -> List[int]:
        if length <= tile_size:
            return [0]
        positions = list(range(0, length - tile_size + 1, stride))
        final = length - tile_size
        if positions[-1] != final:
            positions.append(final)
        return positions


def draw_result(
    image: ImageInput,
    result: DetectionResult,
    output: Union[str, os.PathLike],
    max_dimension: int = 4096,
) -> None:
    """Save a lightweight visualization without requiring OpenCV."""
    array = UnifiedRSDetectionEngine.load_image(image, allow_large_images=True)
    if array.ndim == 2:
        array = np.repeat(array[:, :, None], 3, axis=2)
    canvas = Image.fromarray(array).convert("RGB")
    display_scale = min(1.0, max_dimension / max(canvas.size))
    if display_scale < 1.0:
        canvas = canvas.resize(
            (round(canvas.width * display_scale), round(canvas.height * display_scale)),
            Image.Resampling.LANCZOS,
        )
    draw = ImageDraw.Draw(canvas)
    for detection in result.detections:
        color = (255, 80, 40) if detection.modality == "optical" else (40, 220, 255)
        if detection.bbox_obb is not None:
            points = [(x * display_scale, y * display_scale) for x, y in obb_corners(detection.bbox_obb)]
            draw.line(points + [points[0]], fill=color, width=2)
            label_position = points[0]
        else:
            display_box = [value * display_scale for value in detection.bbox_hbb]
            draw.rectangle(display_box, outline=color, width=2)
            label_position = (display_box[0], display_box[1])
        label = f"{detection.class_name} {detection.score:.2f}"
        text_box = draw.textbbox(label_position, label)
        draw.rectangle(text_box, fill=color)
        draw.text(label_position, label, fill=(0, 0, 0))
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination)


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Optical/SAR remote-sensing detector")
    parser.add_argument("image", help="input image path")
    parser.add_argument("--profile", choices=["official", "dior"], default="official")
    parser.add_argument("--modality", choices=["auto", "optical", "sar", "infrared"], default="auto")
    parser.add_argument("--tasks", nargs="+", choices=["hbb", "obb", "mask"])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--score-threshold", type=float, default=0.3)
    parser.add_argument("--large", action="store_true", help="enable tiled large-image inference")
    parser.add_argument("--allow-large-image", action="store_true", help="allow trusted images above Pillow's safety limit")
    parser.add_argument("--tile-size", type=int, default=800)
    parser.add_argument("--overlap", type=int, default=200)
    parser.add_argument("--enable-sam", action="store_true")
    parser.add_argument("--sm3det-checkpoint", type=Path, default=DEFAULT_SM3DET_CHECKPOINT)
    parser.add_argument("--output", help="JSON output path; defaults to stdout")
    parser.add_argument("--visualization", help="save an annotated image")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_cli().parse_args(argv)
    config = EngineConfig(
        profile=args.profile,
        device=args.device,
        score_threshold=args.score_threshold,
        sm3det_checkpoint=args.sm3det_checkpoint,
        enable_sam=args.enable_sam,
        allow_large_images=args.large or args.allow_large_image,
    )
    engine = UnifiedRSDetectionEngine(config)
    if args.large:
        result = engine.detect_large(
            args.image, args.modality, args.tasks, args.tile_size, args.overlap
        )
    else:
        result = engine.detect(args.image, args.modality, args.tasks)
    payload = json.dumps(result.to_dict(), ensure_ascii=False, indent=2)
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)
    if args.visualization:
        draw_result(args.image, result, args.visualization)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
