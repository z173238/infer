from multi_model_registration.matching.registry import register_adapter, register_backend


# 自注册是模型热插拔的关键边界：新增该 Profile 不需要修改中央注册表、
# CLI 选项列表或 UnifiedMatcher 中的模型分支。
register_backend(
    "xoftr",
    "multi_model_registration.plugins.xoftr.backend",
    "XoFTRBackend",
)
register_adapter(
    "xoftr",
    "multi_model_registration.plugins.xoftr.adapter",
    "XoFTRAdapter",
)


PROFILE = {
    # 插件绑定与最终排序策略。
    "name": "xoftr",
    "backend": "xoftr",
    "adapter": "xoftr",
    "confidence_policy": "model_only",
    "model_confidence_mode": "required",
    "model_conf_normalizer": "identity",
    "model_conf_higher_is_better": True,
    "use_model_conf_initial_filter": False,
    "framework_confidence_policy": "bilateral_structure",
    "confidence_fusion": "weighted_geomean",
    "model_conf_weight": 0.35,
    # 模型文件、输入约束和 XoFTR 官方阈值语义。
    "checkpoint": "weights/xoftr/weights_xoftr_640.ckpt",
    "model_config": None,
    "input_multiple": 8,
    "model_conf_threshold": 0.30,
    "framework_confidence_threshold": 0.0,
    "quality_score_threshold": 0.10,
    "ransac_score_floor": 0.10,
    "structure_blur": 5,
    "enable_local_geom_score": False,
    "local_geom_score_sigma_ratio": 0.5,
    "clone_mode": "deepcopy",
    "strict_checkpoint": True,
}
