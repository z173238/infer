"""与任务配置无关的影像类型常量。"""


class ImgType:
    """标准化策略名称；保持字符串形式以兼容现有配置快照。"""

    AUTO = "AUTO"
    RGB = "RGB"
    SAR = "SAR"
    GRAY = "GRAY"


class ImageTypeDetectionError(RuntimeError):
    """AUTO 无法从有效影像/数组元数据确定标准化策略。"""


__all__ = ["ImageTypeDetectionError", "ImgType"]
