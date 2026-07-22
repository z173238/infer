from __future__ import annotations

from typing import Any, Dict, List


# 堆放垃圾（固废）单类别分割。
# 对应旧框架 mtp_gabage_seg_helper.mtp_gb4c_helper.CATEGORY_INFO。
# 说明：模型输出的 mask 中 0 为背景，1 为「堆放垃圾」。此处不显式列出背景类，
# 与旧算法保持一致（矢量化只保留 id=1）。
CATEGORY_INFO: List[Dict[str, Any]] = [
    {"id": 1, "name": "堆放垃圾", "supercategory": "垃圾", "color": (255, 0, 0)},
]
