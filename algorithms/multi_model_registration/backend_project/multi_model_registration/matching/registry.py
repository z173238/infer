"""轻量插件注册表：仅保存导入路径，真正使用时才导入实现。"""

import importlib

from multi_model_registration.matching.contracts import ConfidencePolicyProtocol


# Backend 负责构建模型、加载权重及创建多卡副本。
BACKEND_REGISTRY = {
    "loftr_ir": (
        "multi_model_registration.plugins.loftr_ir.backend",
        "LoFTRIRBackend",
    ),
    "matchanything_roma": (
        "multi_model_registration.plugins.matchanything_roma.backend",
        "MatchAnythingRomaBackend",
    ),
}

# Adapter 负责把不同模型的输出字段转换为统一契约。
ADAPTER_REGISTRY = {
    "loftr_ir": (
        "multi_model_registration.plugins.loftr_ir.adapter",
        "LoFTRIRAdapter",
    ),
    "matchanything_roma": (
        "multi_model_registration.plugins.matchanything_roma.adapter",
        "MatchAnythingRomaAdapter",
    ),
}

# Confidence policy 只处理评分语义，不负责模型推理。
CONFIDENCE_REGISTRY = {
    "model_only": (
        "multi_model_registration.matching.confidence.configurable",
        "ConfigurableConfidencePolicy",
    ),
    "framework_only": (
        "multi_model_registration.matching.confidence.configurable",
        "ConfigurableConfidencePolicy",
    ),
    "auto_hybrid": (
        "multi_model_registration.matching.confidence.configurable",
        "ConfigurableConfidencePolicy",
    ),
}


def _register(registry, name, module_path, class_name):
    """幂等注册插件；同名但实现不同的重复注册会立即报错。"""
    name = str(name).strip().lower()
    plugin = (str(module_path), str(class_name))
    existing = registry.get(name)
    if existing is not None and existing != plugin:
        raise ValueError(f"Plugin {name!r} is already registered as {existing}")
    registry[name] = plugin


def register_backend(name, module_path, class_name):
    """由自包含 Profile 注册模型 Backend，无需编辑中央分支逻辑。"""
    _register(BACKEND_REGISTRY, name, module_path, class_name)


def register_adapter(name, module_path, class_name):
    """由自包含 Profile 注册输出 Adapter。"""
    _register(ADAPTER_REGISTRY, name, module_path, class_name)


def register_confidence_policy(name, module_path, class_name):
    """注册自定义置信度策略，无需修改统一匹配主流程。"""
    _register(CONFIDENCE_REGISTRY, name, module_path, class_name)


def _build(registry, name, *args, **kwargs):
    """按字符串路径延迟导入并实例化插件。"""
    try:
        module_path, class_name = registry[name]
    except KeyError as exc:
        choices = ", ".join(sorted(registry))
        raise ValueError(f"Unknown plugin {name!r}. Available: {choices}") from exc
    module = importlib.import_module(module_path)
    plugin_class = getattr(module, class_name)
    return plugin_class(*args, **kwargs)


def build_backend(name):
    return _build(BACKEND_REGISTRY, name)


def build_adapter(name, model, runtime_config):
    return _build(ADAPTER_REGISTRY, name, model, runtime_config)


def _validate_confidence_policy(policy, registered_name) -> ConfidencePolicyProtocol:
    """在匹配任务启动前检查插件能力，避免运行到紧凑后处理才失败。"""
    policy_name = getattr(policy, "name", None)
    if not isinstance(policy_name, str) or not policy_name.strip():
        raise TypeError(
            f"Confidence policy {registered_name!r} must expose a non-empty string 'name'"
        )
    if policy_name.strip().lower() != str(registered_name).strip().lower():
        raise TypeError(
            "Confidence policy name mismatch: "
            f"registered={registered_name!r}, object={policy_name!r}"
        )
    uses_framework = getattr(policy, "uses_framework_confidence", None)
    if not isinstance(uses_framework, bool):
        raise TypeError(
            f"Confidence policy {registered_name!r} must declare boolean "
            "'uses_framework_confidence'"
        )
    missing = [
        method_name
        for method_name in ("initial_filter", "score_precomputed")
        if not callable(getattr(policy, method_name, None))
    ]
    if missing:
        raise TypeError(
            f"Confidence policy {registered_name!r} does not satisfy "
            f"ConfidencePolicyProtocol; missing callable(s): {', '.join(missing)}"
        )
    return policy


def build_confidence_policy(name) -> ConfidencePolicyProtocol:
    if name in {"model_only", "framework_only", "auto_hybrid"}:
        module = importlib.import_module("multi_model_registration.matching.confidence.configurable")
        policy = module.ConfigurableConfidencePolicy(name)
    else:
        policy = _build(CONFIDENCE_REGISTRY, name)
    return _validate_confidence_policy(policy, name)
