from dataclasses import dataclass
from typing import Optional, Protocol, runtime_checkable

import numpy as np

from multi_model_registration.pipeline.runtime_config import RuntimeConfig


@dataclass(frozen=True)
class MatcherProfile:
    """单个匹配模型的完整规范：构建方式、置信度语义、阈值和输入约束。"""

    # 插件身份：profile 负责把 backend、adapter 和评分策略原子绑定。
    name: str
    backend: str
    adapter: str
    confidence_policy: str

    # 模型置信度能力：是否必须存在、如何归一化，以及是否参与第一轮筛选。
    model_confidence_mode: str
    model_conf_normalizer: str
    model_conf_higher_is_better: bool
    use_model_conf_initial_filter: bool

    # 框架置信度与融合：框架可独立从影像结构计算分数，也可与模型分数融合。
    framework_confidence_policy: str
    confidence_fusion: str
    model_conf_weight: float

    # 模型构建参数：权重、模型配置、输入尺寸约束和多卡副本构建方式。
    checkpoint: str
    model_config: Optional[str]
    input_multiple: int

    # 分阶段阈值：模型初筛、框架下限、最终排序筛选和 RANSAC 分数下限。
    model_conf_threshold: float
    framework_confidence_threshold: float
    quality_score_threshold: float
    ransac_score_floor: float

    # 后处理及权重加载行为。
    structure_blur: int
    enable_local_geom_score: bool
    local_geom_score_sigma_ratio: float
    clone_mode: str
    strict_checkpoint: bool


@dataclass(frozen=True)
class MatcherRuntimeConfig:
    """随任务和机器变化的运行参数，由 config.py 或命令行动态提供。"""

    tile_size: int
    batch_size: int
    runtime: RuntimeConfig

    def get(self, name, default=None):
        return self.runtime.get(name, default)


@dataclass(frozen=True)
class MatchScores:
    """显式区分模型分数、框架分数和最终排序分数，避免混用置信度语义。"""

    # 模型不提供置信度时为 None；不能再用全 1 冒充“高置信度”。
    model_conf: object
    # 框架根据影像内容独立计算的 [0, 1] 分数。
    framework_conf: object
    # 实际用于质量筛选、排序、NMS 和几何处理的最终分数。
    ranking_score: object
    # 用于日志、回退分支和能力诊断的显式标记。
    has_model_conf: bool


@runtime_checkable
class ConfidencePolicyProtocol(Protocol):
    """第三方置信度插件必须满足的最小稳定接口。"""

    name: str
    uses_framework_confidence: bool

    def initial_filter(
        self,
        model_conf: object,
        model_conf_valid: object,
        profile: MatcherProfile,
    ) -> object:
        """返回模型初筛布尔掩码。"""

    def score_precomputed(
        self,
        model_conf: object,
        model_conf_valid: object,
        framework_conf: object,
        profile: MatcherProfile,
    ) -> MatchScores:
        """融合紧凑结果中的预计算分数。"""


def validate_confidence_filter_result(result, expected_count):
    """统一验证第三方初筛掩码的类型、长度和一维形状。"""
    keep = np.asarray(result)
    if keep.dtype != np.bool_:
        raise TypeError("Confidence initial_filter must return a boolean array")
    keep = keep.reshape(-1)
    if keep.shape != (int(expected_count),):
        raise RuntimeError(
            "Confidence initial_filter returned invalid shape: "
            f"got={keep.shape}, expected=({int(expected_count)},)"
        )
    return keep


def validate_match_scores(scores, expected_count, *, uses_framework_confidence):
    """验证评分对象及逐匹配点数组，禁止 NaN/Inf 或隐式广播。"""
    if not isinstance(scores, MatchScores):
        raise TypeError("Confidence policy score_precomputed must return MatchScores")
    expected_shape = (int(expected_count),)

    def _score_array(name, value, *, required=True):
        if value is None:
            if required:
                raise RuntimeError(f"Confidence {name} is required")
            return None
        array = np.asarray(value, dtype=np.float32).reshape(-1)
        if array.shape != expected_shape:
            raise RuntimeError(
                f"Confidence {name} length mismatch: "
                f"got={array.shape}, expected={expected_shape}"
            )
        if not np.isfinite(array).all():
            raise RuntimeError(f"Confidence {name} contains NaN/Inf")
        if np.any(array < -1e-6) or np.any(array > 1.0 + 1e-6):
            raise RuntimeError(f"Confidence {name} must stay within [0, 1]")
        return np.clip(array, 0.0, 1.0)

    ranking = _score_array("ranking_score", scores.ranking_score)
    framework = _score_array(
        "framework_conf",
        scores.framework_conf,
        required=bool(uses_framework_confidence),
    )
    model = _score_array("model_conf", scores.model_conf, required=False)
    has_model_conf = bool(scores.has_model_conf)
    if has_model_conf != (model is not None):
        raise RuntimeError(
            "Confidence has_model_conf is inconsistent with model_conf"
        )
    return MatchScores(
        model_conf=model,
        framework_conf=framework,
        ranking_score=ranking,
        has_model_conf=has_model_conf,
    )
