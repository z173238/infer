"""统一匹配插件工厂的兼容入口；实现仍由注册表延迟加载。"""

from multi_model_registration.matching.registry import (
    build_adapter,
    build_backend,
    build_confidence_policy,
)

__all__ = ["build_adapter", "build_backend", "build_confidence_policy"]
