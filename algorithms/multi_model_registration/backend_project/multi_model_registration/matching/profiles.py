"""匹配模型 Profile 的自动发现、加载、覆盖和参数校验。"""

import copy
import importlib
import pkgutil
from dataclasses import fields, replace
from typing import Any, Mapping, Optional

from multi_model_registration.matching.contracts import MatcherProfile, MatcherRuntimeConfig
from multi_model_registration.pipeline.runtime_config import RuntimeConfig


def _discover_profile_registry():
    """扫描 configs/matcher_profiles，使新增 profile 自动出现在 CLI 选项中。"""
    package = importlib.import_module("configs.matcher_profiles")
    registry = {
        module.name: f"{package.__name__}.{module.name}"
        for module in pkgutil.iter_modules(package.__path__)
        if not module.name.startswith("_")
    }
    registry.update(
        {
            "matchanything_roma": "multi_model_registration.plugins.matchanything_roma.profile",
            "loftr_ir": "multi_model_registration.plugins.loftr_ir.profile",
            "xoftr": "multi_model_registration.plugins.xoftr.profile",
            "sfoc_fastncc": "multi_model_registration.plugins.sfoc_fastncc.profile",
            "vgsp_xl": "multi_model_registration.plugins.vgsp_xl.profile",
        }
    )
    return registry


PROFILE_REGISTRY = _discover_profile_registry()


def _materialize_runtime_value(value):
    """把 RuntimeConfig 的只读容器复制为 Profile 构建阶段可安全深拷贝的值。"""

    if isinstance(value, Mapping):
        return {key: _materialize_runtime_value(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_materialize_runtime_value(item) for item in value)
    if isinstance(value, frozenset):
        return set(_materialize_runtime_value(item) for item in value)
    return copy.deepcopy(value)


def available_matcher_profiles():
    return tuple(sorted(PROFILE_REGISTRY))


def load_matcher_profile(
    name: str,
    overrides: Optional[Mapping[str, Any]] = None,
) -> MatcherProfile:
    """加载并校验规范 Profile；此阶段不会导入重量级模型实现。"""

    normalized_name = str(name).strip().lower()
    try:
        module_path = PROFILE_REGISTRY[normalized_name]
    except KeyError as exc:
        choices = ", ".join(available_matcher_profiles())
        raise ValueError(f"Unknown matcher profile {name!r}. Available: {choices}") from exc

    module = importlib.import_module(module_path)
    values = copy.deepcopy(module.PROFILE)
    overrides = dict(overrides or {})

    valid_fields = {field.name for field in fields(MatcherProfile)}
    unknown = sorted(set(overrides) - valid_fields)
    if unknown:
        raise ValueError(f"Unknown matcher profile override(s): {', '.join(unknown)}")

    values.update(overrides)
    profile = MatcherProfile(**values)
    if profile.name != normalized_name:
        raise ValueError(
            f"Profile name cannot be changed from {normalized_name!r} to {profile.name!r}"
        )
    _validate_profile(profile)
    return profile


def load_configured_matcher_profile(config_source) -> MatcherProfile:
    """从配置模块或字典读取模型选择，并叠加显式实验覆盖项。"""

    def read(name, default=None):
        if isinstance(config_source, Mapping):
            return config_source.get(name, default)
        return getattr(config_source, name, default)

    name = read("MATCHER_PROFILE", "matchanything_roma")
    overrides = _materialize_runtime_value(
        read("MATCHER_PROFILE_OVERRIDES", {}) or {}
    )
    config_overrides = {
        "checkpoint": read("MATCHER_CHECKPOINT_OVERRIDE"),
        "model_config": _materialize_runtime_value(
            read("MATCHER_MODEL_CONFIG_OVERRIDE")
        ),
    }
    overrides.update({key: value for key, value in config_overrides.items() if value is not None})
    if overrides:
        print(
            "[Matcher Plugin Warning] Canonical profile overrides are active: "
            + ", ".join(sorted(overrides))
        )
    return load_matcher_profile(name, overrides)


def load_matcher_runtime_config(config_source, profile: MatcherProfile) -> MatcherRuntimeConfig:
    """读取 TILE_SIZE/BATCH_SIZE，并按当前模型的输入倍数进行校验。"""

    task_config = RuntimeConfig.from_source(config_source)

    def read(name, default=None):
        return task_config.get(name, default)

    # 运行资源必须来自活动配置，不能藏在模型 Profile 中写死。
    missing = object()
    configured_tile_size = read("TILE_SIZE", missing)
    configured_batch_size = read("BATCH_SIZE", missing)
    if configured_tile_size is missing:
        raise ValueError("TILE_SIZE must be defined in the active config")
    if configured_batch_size is missing:
        raise ValueError("BATCH_SIZE must be defined in the active config")

    tile_size = int(configured_tile_size)
    batch_size = int(configured_batch_size)

    runtime = MatcherRuntimeConfig(
        tile_size=tile_size,
        batch_size=batch_size,
        runtime=task_config,
    )
    _validate_runtime_config(runtime, profile)
    return runtime


def with_profile_overrides(profile: MatcherProfile, **overrides: Any) -> MatcherProfile:
    """生成带实验覆盖的不可变 Profile，并重新执行全部约束检查。"""
    updated = replace(profile, **overrides)
    _validate_profile(updated)
    return updated


def _validate_profile(profile: MatcherProfile) -> None:
    """在模型真正加载前尽早报告拼写、范围和组合语义错误。"""
    if profile.name not in PROFILE_REGISTRY:
        raise ValueError(f"Profile name {profile.name!r} is not registered")
    if profile.input_multiple <= 0:
        raise ValueError("input_multiple must be positive")
    if profile.clone_mode not in {"deepcopy", "rebuild"}:
        raise ValueError("clone_mode must be 'deepcopy' or 'rebuild'")
    from multi_model_registration.matching.registry import (
        ADAPTER_REGISTRY,
        BACKEND_REGISTRY,
        CONFIDENCE_REGISTRY,
    )

    if profile.backend not in BACKEND_REGISTRY:
        raise ValueError(f"Unknown matcher backend: {profile.backend}")
    if profile.adapter not in ADAPTER_REGISTRY:
        raise ValueError(f"Unknown matcher adapter: {profile.adapter}")
    if profile.confidence_policy not in CONFIDENCE_REGISTRY:
        raise ValueError(
            f"Unsupported confidence_policy={profile.confidence_policy!r}. "
            "Allowed values: model_only, framework_only, auto_hybrid. "
            "Migrate old 'structure'/'sobel' values to framework_only and set "
            "framework_confidence_policy explicitly."
        )
    if profile.model_confidence_mode not in {"auto", "required", "optional", "ignore"}:
        raise ValueError("model_confidence_mode must be auto/required/optional/ignore")
    if profile.model_conf_normalizer not in {
        "identity", "sigmoid", "minmax", "percentile", "inverse_minmax"
    }:
        raise ValueError(f"Unknown model confidence normalizer: {profile.model_conf_normalizer}")
    if profile.framework_confidence_policy not in {
        "structure", "bilateral_structure", "sobel", "bilateral_sobel"
    }:
        raise ValueError(
            f"Unknown framework confidence policy: {profile.framework_confidence_policy}"
        )
    if profile.confidence_fusion not in {"weighted_geomean", "weighted_mean"}:
        raise ValueError(f"Unknown confidence fusion: {profile.confidence_fusion}")
    if not 0.0 <= float(profile.model_conf_weight) <= 1.0:
        raise ValueError("model_conf_weight must be between 0 and 1")
    if profile.confidence_policy == "model_only" and profile.model_confidence_mode == "ignore":
        raise ValueError("model_only cannot be used with model_confidence_mode='ignore'")
    if profile.structure_blur <= 0 or profile.structure_blur % 2 == 0:
        raise ValueError("structure_blur must be a positive odd integer")
    if profile.local_geom_score_sigma_ratio <= 0:
        raise ValueError("local_geom_score_sigma_ratio must be positive")
    for field_name in (
        "model_conf_threshold",
        "framework_confidence_threshold",
        "quality_score_threshold",
        "ransac_score_floor",
    ):
        value = float(getattr(profile, field_name))
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"{field_name} must be between 0 and 1")


def _validate_runtime_config(runtime: MatcherRuntimeConfig, profile: MatcherProfile) -> None:
    """校验任务级参数；BATCH_SIZE 的含义始终是每张显卡的 batch。"""
    if runtime.tile_size <= 0:
        raise ValueError("TILE_SIZE must be positive")
    if runtime.tile_size % profile.input_multiple != 0:
        raise ValueError(
            f"TILE_SIZE={runtime.tile_size} is invalid for profile {profile.name!r}; "
            f"it must be divisible by {profile.input_multiple}"
        )
    if runtime.batch_size <= 0:
        raise ValueError("BATCH_SIZE must be positive")
