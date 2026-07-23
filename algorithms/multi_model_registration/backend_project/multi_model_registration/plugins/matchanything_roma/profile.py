from multi_model_registration.matching.registry import register_adapter, register_backend


register_backend(
    "matchanything_roma",
    "multi_model_registration.plugins.matchanything_roma.backend",
    "MatchAnythingRomaBackend",
)
register_adapter(
    "matchanything_roma",
    "multi_model_registration.plugins.matchanything_roma.adapter",
    "MatchAnythingRomaAdapter",
)


PROFILE = {
    # 插件绑定与评分语义：保留原 MatchAnything 行为，模型分数先门控，
    # 最终仍使用图 A 的结构张量分数排序。
    "name": "matchanything_roma",
    "backend": "matchanything_roma",
    "adapter": "matchanything_roma",
    "confidence_policy": "framework_only",
    "model_confidence_mode": "optional",
    "model_conf_normalizer": "identity",
    "model_conf_higher_is_better": True,
    "use_model_conf_initial_filter": True,
    "framework_confidence_policy": "structure",
    "confidence_fusion": "weighted_geomean",
    "model_conf_weight": 0.35,
    # 模型文件和输入约束。56 来自 ROMA 网络的下采样层级要求。
    "checkpoint": "weights/matchanything/matchanything_roma.ckpt",
    "model_config": "multi_model_registration/plugins/matchanything_roma/configs/roma_model.py",
    "input_multiple": 56,
    # 分阶段阈值与后处理选项；具体执行顺序见根目录 README。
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
