"""Open-vocabulary object detection — LAE-DINO.

Categories are text-driven and dynamic. The ``texts`` field in the infer config
(e.g. ``"airplane . ship . vehicle . bridge"``) defines detection targets at
runtime. This file provides a default set for common remote sensing scenarios.
"""

from typing import Any, Dict, List

CATEGORY_INFO: List[Dict[str, Any]] = [
    {"id": 0, "name": "airplane", "supercategory": "airplane", "color": (255, 0, 0)},
    {"id": 1, "name": "ship", "supercategory": "ship", "color": (0, 255, 0)},
    {"id": 2, "name": "vehicle", "supercategory": "vehicle", "color": (0, 0, 255)},
    {"id": 3, "name": "bridge", "supercategory": "bridge", "color": (255, 255, 0)},
    {"id": 4, "name": "harbor", "supercategory": "harbor", "color": (255, 0, 255)},
    {"id": 5, "name": "storage tank", "supercategory": "storage tank", "color": (0, 255, 255)},
]
