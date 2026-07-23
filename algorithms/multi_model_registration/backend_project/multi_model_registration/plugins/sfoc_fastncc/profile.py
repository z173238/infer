from multi_model_registration.matching.registry import register_adapter, register_backend


# Self-registration keeps the plugin independent of the central registry.
register_backend(
    "sfoc_fastncc",
    "multi_model_registration.plugins.sfoc_fastncc.backend",
    "SFOCFastNCCBackend",
)
register_adapter(
    "sfoc_fastncc",
    "multi_model_registration.plugins.sfoc_fastncc.adapter",
    "SFOCFastNCCAdapter",
)


PROFILE = {
    "name": "sfoc_fastncc",
    "backend": "sfoc_fastncc",
    "adapter": "sfoc_fastncc",
    "confidence_policy": "model_only",
    "model_confidence_mode": "required",
    "model_conf_normalizer": "identity",
    "model_conf_higher_is_better": True,
    "use_model_conf_initial_filter": True,
    "framework_confidence_policy": "bilateral_structure",
    "confidence_fusion": "weighted_geomean",
    "model_conf_weight": 1.0,
    # SFOC is a fixed analytical descriptor and has no checkpoint.
    "checkpoint": None,
    "model_config": None,
    "input_multiple": 1,
    # Confidence is (NCC + 1) / 2. Random/ambiguous NCC around zero maps to 0.5.
    "model_conf_threshold": 0.55,
    "framework_confidence_threshold": 0.0,
    "quality_score_threshold": 0.55,
    "ransac_score_floor": 0.50,
    "structure_blur": 5,
    "enable_local_geom_score": False,
    "local_geom_score_sigma_ratio": 0.5,
    "clone_mode": "deepcopy",
    "strict_checkpoint": False,
}
