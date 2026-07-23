"""Canonical VGSP-XL profile and inference tuning settings.

All model-specific accuracy and throughput parameters stay here. MatchAnything-IR's
root config.py only needs MATCHER_PROFILE="vgsp_xl" (or use --matcher-profile).
BATCH_SIZE remains a machine/runtime setting by framework contract.
"""

import json

from multi_model_registration.matching.registry import register_adapter, register_backend


register_backend(
    "vgsp_xl",
    "multi_model_registration.plugins.vgsp_xl.backend",
    "VGSPXLBackend",
)
register_adapter(
    "vgsp_xl",
    "multi_model_registration.plugins.vgsp_xl.adapter",
    "VGSPXLAdapter",
)


VGSP_MODEL_CONFIG = {
    # DINOv3 assets are resolved in order. The sibling VGSP-Matcher-L paths let
    # an existing training checkout be reused without duplicating large files.
    "dinov3_repo_candidates": [
        "multi_model_registration/plugins/vgsp_xl/vendor/dinov3",
        "external/dinov3",
        "../VGSP-Matcher-L/external/dinov3",
    ],
    "dinov3_weight_candidates": [
        "weights/vgsp_xl/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth",
        "weights/dinov3/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth",
        "../VGSP-Matcher-L/weights/dinov3/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth",
    ],

    # Inference precision and CUDA kernel policy. bf16 is preferred on Ampere+
    # because it cuts activation memory while preserving a much wider exponent
    # range than fp16. Unsupported GPUs fall back to fp16 automatically.
    "inference_dtype": "bfloat16",
    "channels_last": True,
    "allow_tf32": True,
    "cudnn_benchmark": True,
    "float32_matmul_precision": "high",

    # Positive values cap the model-side batch on each GPU. A value of 0 means
    # "use the complete valid framework batch" so config.py BATCH_SIZE becomes
    # the actual network batch. On 32-GiB RTX 5090 cards, start with 4 or 8 and
    # increase empirically; 0 may try all 32 tiles at once and can OOM.
    "model_microbatch_size": 0,

    # These chunk sizes only change work partitioning, not the matching rule.
    # Larger chunks reduce Python launch overhead and improve GPU occupancy.
    "local_correlation_chunk_size": 2048,
    "fullres_sfoc_chunk_size": 512,

    # Keep the trained accuracy path enabled. Set to 0 only for a deliberate
    # speed ablation; the canonical production profile retains full-res SFOC.
    "fullres_sfoc_top_k": 2048,

    # torch.compile is deliberately off: the model contains data-dependent
    # selection and top-K refinement, which otherwise causes graph breaks and
    # unstable first-run latency. The dense CUDA work is accelerated by AMP.
    "torch_compile": False,
    "torch_compile_mode": "reduce-overhead",

    # Modality defaults are only used when TYPE_A/TYPE_B are AUTO/unknown.
    "default_modality0": "unknown",
    "default_modality1": "unknown",
}


PROFILE = {
    "name": "vgsp_xl",
    "backend": "vgsp_xl",
    "adapter": "vgsp_xl",

    # VGSP exports calibrated confidence. Using model_only avoids recomputing
    # framework structure/Sobel confidence, which was the main slow path in the
    # previous integration and could leave GPUs waiting on CPU post-processing.
    "confidence_policy": "framework_only",
    "model_confidence_mode": "optional",
    "model_conf_normalizer": "identity",
    "model_conf_higher_is_better": True,
    "use_model_conf_initial_filter": True,
    "framework_confidence_policy": "structure",
    "confidence_fusion": "weighted_geomean",
    "model_conf_weight": 0.35,

    "checkpoint": "weights/vgsp_xl/vgsp_xl_hybrid.pt",
    # MatcherProfile currently defines model_config as a string. Keeping an
    # inline JSON payload lets all plugin-specific controls remain in this file.
    "model_config": json.dumps(VGSP_MODEL_CONFIG, sort_keys=True),
    "input_multiple": 16,

    # The model already performs adaptive confidence, cycle, uncertainty, grid
    # coverage and spatial-NMS filtering internally. Framework thresholds stay
    # permissive and only remove very weak residual candidates.
    "model_conf_threshold": 0.15,
    "framework_confidence_threshold": 0.05,
    "quality_score_threshold": 0.05,
    "ransac_score_floor": 0.02,
    "structure_blur": 5,
    "enable_local_geom_score": True,
    "local_geom_score_sigma_ratio": 0.5,
    "clone_mode": "deepcopy",
    "strict_checkpoint": True,
}
