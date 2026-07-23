from __future__ import annotations

from ht_infer.algorithms.geospatial_yolo_detection.algorithm import (
    GeospatialYoloDetectionAlgorithm,
)
from ht_infer.core.registry import register_algorithm


class BridgeDetectAlgorithm(GeospatialYoloDetectionAlgorithm):
    name = "bridge_detect"
    checkpoint_env = "BRIDGE_DETECT_CKPT"
    category_name = "桥梁"
    supercategory = "桥梁检测"
    color = (0, 255, 0)


register_algorithm(BridgeDetectAlgorithm.name, BridgeDetectAlgorithm)
