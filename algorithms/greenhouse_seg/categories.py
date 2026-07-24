"""
Greenhouse Segmentation 类别定义 — 农业塑料大棚语义分割。

符合 ht_infer 框架规范:
  - id 从 0 开始连续编号
  - name 为中文名，写入 SHP 的 class_name 字段
  - color 为 (R, G, B) tuple，用于可视化
"""

from typing import Any, Dict, List

CATEGORY_INFO: List[Dict[str, Any]] = [
    {
        "id": 0,
        "name": "背景",
        "supercategory": "背景",
        "color": (0, 0, 0),
    },
    {
        "id": 1,
        "name": "农业塑料大棚与地膜",
        "supercategory": "大棚",
        "color": (0, 155, 0),
    },
]
