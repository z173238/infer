from multi_model_registration.matching.registry import register_adapter, register_backend


register_backend(
    "loftr_ir",
    "multi_model_registration.plugins.loftr_ir.backend",
    "LoFTRIRBackend",
)
register_adapter(
    "loftr_ir",
    "multi_model_registration.plugins.loftr_ir.adapter",
    "LoFTRIRAdapter",
)


PROFILE = {
    # 插件绑定与评分语义：LoFTR 的 mconf 是必需字段，并直接作为最终排序分数。
    "name": "loftr_ir",
    "backend": "loftr_ir",
    "adapter": "loftr_ir",
    "confidence_policy": "model_only",
    "model_confidence_mode": "required",
    "model_conf_normalizer": "identity",
    "model_conf_higher_is_better": True,
    "use_model_conf_initial_filter": True,
    "framework_confidence_policy": "bilateral_structure",
    "confidence_fusion": "weighted_geomean",
    "model_conf_weight": 0.35,
    # 模型文件和输入约束。LoFTR 输入尺寸必须能被 8 整除。
    "checkpoint": "weights/loftr_ir/outdoor_ds.ckpt",
    "model_config": None,
    "input_multiple": 8,
    # 保留 LoFTR-IR 原有阈值语义，不叠加框架结构分数和局部几何权重。
    "model_conf_threshold": 0.30,
    "framework_confidence_threshold": 0.0,
    "quality_score_threshold": 0.30,
    "ransac_score_floor": 0.30,
    "structure_blur": 5,
    "enable_local_geom_score": False,
    "local_geom_score_sigma_ratio": 0.5,
    "clone_mode": "deepcopy",
    "strict_checkpoint": True,
}
