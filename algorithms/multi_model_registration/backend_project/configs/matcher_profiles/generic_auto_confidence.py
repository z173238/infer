PROFILE = {
    # 自动置信度策略示例：当前仍复用 MatchAnything 的 Backend 和 Adapter，
    # 它展示的是“有模型分数则融合、缺失则逐点回退”的语义，不是独立模型。
    "name": "generic_auto_confidence",
    "backend": "matchanything_roma",
    "adapter": "matchanything_roma",
    "confidence_policy": "auto_hybrid",
    "model_confidence_mode": "auto",
    "model_conf_normalizer": "identity",
    "model_conf_higher_is_better": True,
    "use_model_conf_initial_filter": False,
    "framework_confidence_policy": "bilateral_structure",
    "confidence_fusion": "weighted_geomean",
    "model_conf_weight": 0.35,
    # 模型文件和输入约束随当前绑定的 MatchAnything 实现保持一致。
    "checkpoint": "weights/matchanything/matchanything_roma.ckpt",
    "model_config": "multi_model_registration/plugins/matchanything_roma/configs/roma_model.py",
    "input_multiple": 56,
    # 不做模型初筛，让 auto_hybrid 统一负责归一化、融合和缺失值回退。
    "model_conf_threshold": 0.15,
    "framework_confidence_threshold": 0.05,
    "quality_score_threshold": 0.05,
    "ransac_score_floor": 0.02,
    "structure_blur": 5,
    "enable_local_geom_score": True,
    "local_geom_score_sigma_ratio": 0.5,
    "clone_mode": "deepcopy",
    "strict_checkpoint": False,
}
