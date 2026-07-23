"""YOLO OBB 模型加载与批量推理.

支持旋转框 (Oriented Bounding Box) 检测，处理 letterbox 坐标映射。
"""

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO


def resolve_device(device: str) -> torch.device:
    """解析设备参数字符串为 torch.device."""
    device = str(device).strip().lower()
    if device == "cpu" or not torch.cuda.is_available():
        return torch.device("cpu")
    if device.isdigit():
        return torch.device(f"cuda:{device}")
    return torch.device(device)


def letterbox_rgb(image: np.ndarray, size: int) -> tuple:
    """等比缩放并居中填充 RGB 图像到目标正方形尺寸.

    Args:
        image: 输入图像 (H, W, 3) uint8.
        size: 目标正方形边长.

    Returns:
        (padded_image, gain, pad_x, pad_y)
    """
    height, width = image.shape[:2]
    gain = min(size / height, size / width)
    new_width = int(round(width * gain))
    new_height = int(round(height * gain))
    resized = Image.fromarray(image).resize(
        (new_width, new_height), Image.BILINEAR
    )
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    pad_x = int(round((size - new_width) / 2 - 0.1))
    pad_y = int(round((size - new_height) / 2 - 0.1))
    canvas.paste(resized, (pad_x, pad_y))
    return np.asarray(canvas, dtype=np.uint8), gain, pad_x, pad_y


def scale_letterbox_corners(
    corners: np.ndarray, gain: float, pad_x: int, pad_y: int,
    original_shape: tuple,
) -> np.ndarray:
    """将 letterbox 空间中的 OBB 角点映射回原始图像坐标.

    Args:
        corners: (N, 4, 2) 角点坐标数组（letterbox 空间）.
        gain: 缩放因子.
        pad_x: X 方向填充像素.
        pad_y: Y 方向填充像素.
        original_shape: 原始图像 (H, W).

    Returns:
        (N, 4, 2) 原始图像中的角点坐标.
    """
    # 兼容 (4,2) 和 (N,4,2) 两种输入
    single = (corners.ndim == 2)
    if single:
        corners = corners[np.newaxis, :, :]  # (4,2) → (1,4,2)

    corners = corners.copy()
    corners[:, :, 0] -= pad_x
    corners[:, :, 1] -= pad_y
    corners[:, :, :] /= gain
    height, width = original_shape[:2]
    corners[:, :, 0] = corners[:, :, 0].clip(0, width)
    corners[:, :, 1] = corners[:, :, 1].clip(0, height)

    if single:
        corners = corners[0]  # (1,4,2) → (4,2)
    return corners


def get_class_name(names, cls_id: int) -> str:
    """从模型 names 中解析类别名称."""
    if isinstance(names, dict):
        return names.get(int(cls_id), str(cls_id))
    if isinstance(names, (list, tuple)) and 0 <= int(cls_id) < len(names):
        return names[int(cls_id)]
    return str(cls_id)


def predict_tiles(
    model, tiles: list, conf: float = 0.25, iou: float = 0.7,
    max_det: int = 500, imgsz: int = 800, device: str = "0",
) -> list:
    """对一批影像瓦片执行 YOLO OBB 推理.

    Args:
        model: ultralytics YOLO 模型实例.
        tiles: 瓦片信息列表，每项 {image, tile_id, x_off, y_off}.
        conf: 置信度阈值.
        iou: 瓦片级 NMS IoU 阈值.
        max_det: 每瓦片最大检出数.
        imgsz: 推理图像尺寸.
        device: 设备字符串.

    Returns:
        OBB 检测结果列表，每项为包含全局像素坐标多边形的字典.
    """
    if not tiles:
        return []

    dev = resolve_device(device)
    tensors = []
    meta = []
    for item in tiles:
        rgb = item["image"]
        padded, gain, pad_x, pad_y = letterbox_rgb(rgb, imgsz)
        tensor = torch.tensor(
            np.ascontiguousarray(padded.transpose(2, 0, 1)).copy(),
            dtype=torch.float32,
        ) / 255.0
        tensors.append(tensor)
        meta.append((rgb.shape, gain, pad_x, pad_y))

    images = torch.stack(tensors, dim=0).to(dev)
    with torch.inference_mode():
        preds = model.model(images)

    # OBB 模型输出处理
    from ultralytics.utils.nms import non_max_suppression
    results = non_max_suppression(
        preds, conf, iou,
        max_det=max_det,
        nc=len(model.names) if model.names else 0,
        end2end=getattr(model.model, "end2end", False),
        rotated=True,  # OBB 需要 rotated NMS
    )

    names = getattr(model, "names", None) or getattr(model.model, "names", {})
    detections = []

    for item, result, item_meta in zip(tiles, results, meta):
        if result is None or len(result) == 0:
            continue

        original_shape, gain, pad_x, pad_y = item_meta
        x_off = item["x_off"]
        y_off = item["y_off"]
        tile_id = item["tile_id"]

        # OBB 格式: result[:, :5] = (x,y,w,h,theta) in letterbox space
        # 需要从 (x,y,w,h,theta) 转为 4 个角点
        obb = result[:, :5].detach().cpu().numpy()
        confs = result[:, 5].detach().cpu().numpy()
        cls_ids = result[:, 6].detach().cpu().numpy().astype(int)

        for i in range(len(obb)):
            corners = _obb_to_corners(obb[i])
            # 映射回原始瓦片坐标
            corners = scale_letterbox_corners(
                corners, gain, pad_x, pad_y, original_shape,
            )
            # 转换为全局像素坐标
            corners[:, 0] += x_off
            corners[:, 1] += y_off

            detections.append({
                "cls_id": int(cls_ids[i]),
                "cls_name": str(get_class_name(names, cls_ids[i])),
                "conf": float(confs[i]),
                "corners": corners.tolist(),  # [[x1,y1], [x2,y2], [x3,y3], [x4,y4]]
                "tile_id": int(tile_id),
            })

    return detections


def _obb_to_corners(obb: np.ndarray) -> np.ndarray:
    """将 YOLO OBB 的 (cx, cy, w, h, theta) 转为 4 个角点坐标.

    Args:
        obb: shape (5,) — [cx, cy, width, height, theta_radians].

    Returns:
        corners: shape (4, 2) — 4 个角点 [[x1,y1], [x2,y2], [x3,y3], [x4,y4]].
    """
    cx, cy, w, h, theta = obb
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)

    # 未旋转时的 4 个角点（以中心为原点）
    offsets = np.array([
        [-w / 2, -h / 2],
        [ w / 2, -h / 2],
        [ w / 2,  h / 2],
        [-w / 2,  h / 2],
    ])

    # 旋转矩阵
    rotation = np.array([
        [cos_t, -sin_t],
        [sin_t,  cos_t],
    ])

    corners = offsets @ rotation.T + np.array([cx, cy])
    return corners


def load_model(model_path: str, device: str = "0"):
    """加载 YOLO OBB 模型并移至指定设备.

    Args:
        model_path: 模型权重文件路径 (.pt).
        device: 设备字符串.

    Returns:
        ultralytics YOLO 模型实例（已设为 eval 模式）.
    """
    model = YOLO(str(model_path))
    dev = resolve_device(device)
    model.model.to(dev)
    model.model.eval()
    return model
