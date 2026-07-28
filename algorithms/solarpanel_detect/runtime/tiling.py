"""TIF 影像滑动窗口裁剪.

计算瓦片网格，从 GeoTIFF 中读取瓦片并进行百分位归一化。
"""

import numpy as np
from rasterio.windows import Window


def tile_offsets(length: int, tile_size: int, overlap: int) -> list:
    """计算单轴方向上的瓦片起始像素偏移量.

    Args:
        length: 影像在该轴的像素长度.
        tile_size: 瓦片尺寸（像素）.
        overlap: 相邻瓦片重叠像素数.

    Returns:
        起始偏移量列表.
    """
    if length <= tile_size:
        return [0]
    step = tile_size - overlap
    if step <= 0:
        raise ValueError("overlap 必须小于 tile_size")
    offsets = list(range(0, length - tile_size + 1, step))
    last = length - tile_size
    if offsets[-1] != last:
        offsets.append(last)
    return offsets


def to_uint8(image: np.ndarray) -> np.ndarray:
    """逐波段 2%-98% 百分位拉伸到 uint8.

    Args:
        image: 输入图像 (H, W, C) float32/uint16 等.

    Returns:
        uint8 归一化图像.
    """
    if image.dtype == np.uint8:
        return image
    output = np.zeros(image.shape, dtype=np.uint8)
    for band_idx in range(image.shape[2]):
        band = image[:, :, band_idx].astype(np.float32)
        valid = np.isfinite(band)
        if not valid.any():
            continue
        low, high = np.percentile(band[valid], (2, 98))
        if high <= low:
            high = float(band[valid].max())
            low = float(band[valid].min())
        if high <= low:
            continue
        output[:, :, band_idx] = np.clip(
            (band - low) * 255.0 / (high - low), 0, 255
        ).astype(np.uint8)
    return output


def read_tile(dataset, x_off: int, y_off: int, tile_size: int) -> np.ndarray:
    """从 rasterio 数据集中读取一个瓦片窗口，返回 RGB uint8 图像.

    Args:
        dataset: rasterio 打开的影像数据集.
        x_off: 窗口左上角 X 偏移（像素）.
        y_off: 窗口左上角 Y 偏移（像素）.
        tile_size: 瓦片尺寸（像素）.

    Returns:
        (H, W, 3) uint8 RGB 图像，或 None（空白瓦片）.
    """
    width = min(tile_size, dataset.width - x_off)
    height = min(tile_size, dataset.height - y_off)
    if width <= 0 or height <= 0:
        return None
    indexes = list(range(1, min(dataset.count, 3) + 1))
    data = dataset.read(
        indexes=indexes,
        window=Window(x_off, y_off, width, height),
        boundless=False,
    )
    if data.shape[0] == 1:
        data = np.repeat(data, 3, axis=0)
    elif data.shape[0] == 2:
        data = np.concatenate([data, data[:1]], axis=0)
    image = np.moveaxis(data, 0, -1)
    image = to_uint8(image)
    image = np.ascontiguousarray(image[:, :, :3], dtype=np.uint8)

    # 跳过空白瓦片
    if image.size == 0 or image.max() == image.min():
        return None

    return image


def get_tile_records(dataset, tile_size: int, overlap: int) -> list:
    """计算整幅影像的瓦片网格.

    Args:
        dataset: rasterio 打开的影像数据集.
        tile_size: 瓦片尺寸（像素）.
        overlap: 相邻瓦片重叠像素数.

    Returns:
        瓦片记录列表，每项 {tile_id, x_off, y_off}.
    """
    x_offsets = tile_offsets(dataset.width, tile_size, overlap)
    y_offsets = tile_offsets(dataset.height, tile_size, overlap)
    records = []
    tile_index = 0
    for y_off in y_offsets:
        for x_off in x_offsets:
            tile_index += 1
            records.append({
                "tile_id": tile_index,
                "x_off": x_off,
                "y_off": y_off,
            })
    return records
