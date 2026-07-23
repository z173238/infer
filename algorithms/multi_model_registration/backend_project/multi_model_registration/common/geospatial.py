"""匹配与评估共享的坐标参考系和地面分辨率工具。"""

import math

from osgeo import osr


def _set_traditional_axis_order(spatial_ref):
    """统一使用传统 GIS 的 ``x=经度/easting, y=纬度/northing`` 轴序。"""
    strategy = getattr(osr, "OAMS_TRADITIONAL_GIS_ORDER", None)
    setter = getattr(spatial_ref, "SetAxisMappingStrategy", None)
    if strategy is not None and setter is not None:
        setter(strategy)
    return spatial_ref


def spatial_reference_from_user_input(projection, *, label="CRS"):
    """解析 WKT/EPSG/PROJ 字符串，并在失败时提供可定位的错误信息。"""
    if projection is None or not str(projection).strip():
        raise ValueError(f"{label} is missing")

    spatial_ref = osr.SpatialReference()
    try:
        error_code = spatial_ref.SetFromUserInput(str(projection))
    except Exception as exc:
        raise ValueError(f"{label} is invalid: {exc}") from exc
    if error_code not in (None, 0):
        raise ValueError(f"{label} is invalid (OSR error code {error_code})")
    return _set_traditional_axis_order(spatial_ref)


def projections_match(source_proj, target_proj):
    """判断两个 CRS 是否在空间语义上等价，而不只比较 WKT 文本。"""
    source_missing = source_proj is None or not str(source_proj).strip()
    target_missing = target_proj is None or not str(target_proj).strip()
    if source_missing or target_missing:
        return source_missing and target_missing
    try:
        source_srs = spatial_reference_from_user_input(source_proj, label="source CRS")
        target_srs = spatial_reference_from_user_input(target_proj, label="target CRS")
        return bool(source_srs.IsSame(target_srs))
    except ValueError:
        return False


def create_coordinate_transformation(source_proj, target_proj):
    """创建传统 GIS 轴序的坐标转换；同 CRS 时返回 ``None`` 快路径。"""
    source_srs = spatial_reference_from_user_input(source_proj, label="source CRS")
    target_srs = spatial_reference_from_user_input(target_proj, label="target CRS")
    if bool(source_srs.IsSame(target_srs)):
        return None
    try:
        transformation = osr.CoordinateTransformation(source_srs, target_srs)
    except Exception as exc:
        raise ValueError(f"Cannot create CRS transformation: {exc}") from exc
    if transformation is None:
        raise ValueError("Cannot create CRS transformation")
    return transformation


def transform_point(transformation, x, y):
    """转换一个二维点，并拒绝 PROJ 返回的 NaN/Inf。"""
    if transformation is None:
        return float(x), float(y)
    try:
        transformed = transformation.TransformPoint(float(x), float(y))
    except Exception as exc:
        raise ValueError(f"Coordinate transformation failed at ({x}, {y}): {exc}") from exc
    tx, ty = float(transformed[0]), float(transformed[1])
    if not math.isfinite(tx) or not math.isfinite(ty):
        raise ValueError(
            f"Coordinate transformation returned a non-finite point for ({x}, {y})"
        )
    return tx, ty


def estimate_pixel_axis_sizes_m(
    geotransform,
    projection,
    width,
    height,
    *,
    assume_small_unprojected_is_geographic=False,
):
    """分别返回两个完整像元轴向量的米制长度。"""
    if not geotransform:
        return None

    gt = tuple(float(value) for value in geotransform)
    pixel_x = math.hypot(gt[1], gt[4])
    pixel_y = math.hypot(gt[2], gt[5])
    if pixel_x <= 0.0 or pixel_y <= 0.0:
        return None

    if projection:
        try:
            spatial_ref = spatial_reference_from_user_input(projection)
            if spatial_ref.IsProjected():
                unit_to_meter = float(spatial_ref.GetLinearUnits() or 1.0)
                return pixel_x * unit_to_meter, pixel_y * unit_to_meter
            if spatial_ref.IsGeographic():
                center_x = float(width) * 0.5
                center_y = float(height) * 0.5
                latitude = gt[3] + center_x * gt[4] + center_y * gt[5]
                meters_per_lon = 111320.0 * max(
                    0.01, abs(math.cos(math.radians(latitude)))
                )
                meters_per_lat = 110540.0
                meters_x = math.hypot(
                    gt[1] * meters_per_lon,
                    gt[4] * meters_per_lat,
                )
                meters_y = math.hypot(
                    gt[2] * meters_per_lon,
                    gt[5] * meters_per_lat,
                )
                return meters_x, meters_y
        except ValueError:
            pass

    # 无有效 CRS 时保留旧兼容约定：较大坐标步长按米处理；小数坐标按
    # 经纬度近似，且仍使用完整旋转轴向量。
    if not assume_small_unprojected_is_geographic or max(pixel_x, pixel_y) > 0.1:
        return pixel_x, pixel_y
    center_x = float(width) * 0.5
    center_y = float(height) * 0.5
    latitude = gt[3] + center_x * gt[4] + center_y * gt[5]
    meters_per_lon = 111320.0 * max(
        0.01, abs(math.cos(math.radians(latitude)))
    )
    meters_per_lat = 110540.0
    return (
        math.hypot(gt[1] * meters_per_lon, gt[4] * meters_per_lat),
        math.hypot(gt[2] * meters_per_lon, gt[5] * meters_per_lat),
    )


def estimate_gsd_m(geotransform, projection, width, height):
    """把两个米制像元轴长度汇总为几何平均 GSD。"""
    axis_sizes = estimate_pixel_axis_sizes_m(
        geotransform, projection, width, height
    )
    if axis_sizes is None:
        return None
    pixel_x_m, pixel_y_m = axis_sizes
    approximate = math.sqrt(pixel_x_m * pixel_y_m)
    return approximate if approximate > 0.001 else None
