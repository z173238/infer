"""检测结果后处理.

包括：像素→地理坐标转换、跨瓦片旋转框 NMS、ESRI Shapefile 输出。
"""

import fiona
import numpy as np
from shapely.geometry import Polygon, mapping
from shapely.ops import unary_union


def pixel_to_geo(corners: list, transform) -> Polygon:
    """将 4 个像素坐标角点转换为地理坐标 Polygon.

    Args:
        corners: [[x1,y1], [x2,y2], [x3,y3], [x4,y4]] 像素坐标.
        transform: rasterio affine transform.

    Returns:
        shapely Polygon（地理坐标）.
    """
    points = [transform * (x, y) for x, y in corners]
    return Polygon(points)


def rotated_iou(poly_a: Polygon, poly_b: Polygon) -> float:
    """计算两个旋转矩形的 IoU（基于 Shapely 多边形求交/并）.

    Args:
        poly_a, poly_b: shapely Polygon 对象.

    Returns:
        IoU 值 [0, 1].
    """
    if not poly_a.is_valid:
        poly_a = poly_a.buffer(0)
    if not poly_b.is_valid:
        poly_b = poly_b.buffer(0)
    try:
        intersection = poly_a.intersection(poly_b).area
        union = poly_a.union(poly_b).area
    except Exception:
        return 0.0
    if union < 1e-9:
        return 0.0
    return intersection / union


def global_nms(
    detections: list, iou_threshold: float = 0.5,
) -> list:
    """跨瓦片全局类别感知贪心 NMS（旋转框 IoU）.

    按置信度降序排列，抑制同类中 IoU 超过阈值的低置信度检测。

    Args:
        detections: 检测结果列表，每项需含 geometry (shapely Polygon).
        iou_threshold: IoU 阈值，超过此值且同类则抑制.

    Returns:
        保留的检测结果列表.
    """
    if not detections:
        return []

    # 确保每个检测都有 geometry
    for d in detections:
        if "geometry" not in d:
            d["geometry"] = Polygon(d["corners"])

    scores = np.array([d["conf"] for d in detections], dtype=np.float32)
    classes = np.array([d["cls_id"] for d in detections], dtype=np.int32)
    order = scores.argsort()[::-1]
    keep = []

    while order.size > 0:
        current = order[0]
        keep.append(current)
        if order.size == 1:
            break

        rest = order[1:]
        poly_current = detections[current]["geometry"]
        keep_mask = np.ones(len(rest), dtype=bool)

        for i, idx in enumerate(rest):
            if classes[idx] != classes[current]:
                continue
            iou_val = rotated_iou(poly_current, detections[idx]["geometry"])
            if iou_val > iou_threshold:
                keep_mask[i] = False

        order = rest[keep_mask]

    return [detections[i] for i in keep]


def add_detection_geometries(detections: list, transform) -> list:
    """为每个检测结果附加地理坐标 Polygon geometry.

    Args:
        detections: 检测结果列表，每项含 corners.
        transform: rasterio affine transform.

    Returns:
        附加了 geometry 字段的检测结果列表.
    """
    for detection in detections:
        detection["geometry"] = pixel_to_geo(
            detection["corners"], transform,
        )
    return detections


def save_shapefile(
    detections: list, out_path: str, crs,
    merge_iou: float = 0.5,
) -> int:
    """对检测结果执行全局 NMS 并保存为 ESRI Shapefile.

    Args:
        detections: 检测结果列表.
        out_path: 输出 .shp 文件路径.
        crs: 坐标参考系（rasterio CRS 对象）.
        merge_iou: 全局 NMS IoU 阈值.

    Returns:
        合并后的最终检测数量.
    """
    merged = global_nms(detections, merge_iou)

    schema = {
        "geometry": "Polygon",
        "properties": {
            "cls_id": "int",
            "cls_name": "str:80",
            "conf": "float",
            "tile_id": "int",
        },
    }

    open_kwargs = {
        "driver": "ESRI Shapefile",
        "schema": schema,
        "encoding": "utf-8",
    }
    if crs:
        open_kwargs["crs_wkt"] = (
            crs.to_wkt() if hasattr(crs, "to_wkt") else str(crs)
        )

    with fiona.open(str(out_path), "w", **open_kwargs) as sink:
        for detection in merged:
            geom = detection.get("geometry")
            if geom is None:
                geom = Polygon(detection["corners"])
            if not geom.is_valid:
                geom = geom.buffer(0)
            sink.write({
                "geometry": mapping(geom),
                "properties": {
                    "cls_id": int(detection["cls_id"]),
                    "cls_name": str(detection["cls_name"]),
                    "conf": float(detection["conf"]),
                    "tile_id": int(detection["tile_id"]),
                },
            })

    return len(merged)
