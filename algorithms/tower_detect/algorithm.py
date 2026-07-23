from __future__ import annotations

from ht_infer.algorithms.geospatial_yolo_detection.algorithm import (
    GeospatialYoloDetectionAlgorithm,
)
from ht_infer.core.registry import register_algorithm


class TowerDetectAlgorithm(GeospatialYoloDetectionAlgorithm):
    name = "tower_detect"
    checkpoint_env = "TOWER_DETECT_CKPT"
    category_name = "电塔"
    supercategory = "电塔检测"
    color = (255, 165, 0)


register_algorithm(TowerDetectAlgorithm.name, TowerDetectAlgorithm)
