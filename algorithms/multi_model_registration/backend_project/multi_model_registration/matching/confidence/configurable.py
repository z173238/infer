"""可组合置信度策略：统一模型分数、影像结构分数、归一化和融合逻辑。"""

import numpy as np

from multi_model_registration.matching.contracts import MatchScores


def sample_score_map(score_map, kpts0):
    """按关键点坐标采样二维评分图，并把越界坐标裁剪到有效范围。"""

    x = np.clip(np.round(kpts0[:, 0]).astype(np.int64), 0, score_map.shape[1] - 1)
    y = np.clip(np.round(kpts0[:, 1]).astype(np.int64), 0, score_map.shape[0] - 1)
    return score_map[y, x]


def _as_gray_float(image):
    """把 CHW/HWC/灰度输入转换为 float32 单通道影像。"""
    image = np.asarray(image)
    if image.ndim == 3:
        if image.shape[0] in (1, 3):
            image = image.mean(axis=0)
        else:
            image = image.mean(axis=-1)
    image = image.astype(np.float32, copy=False)
    if image.size and np.nanmax(image) > 2.0:
        image = image / 255.0
    return image


def _robust_unit_interval(values, low_percentile=5.0, high_percentile=95.0):
    """使用分位数鲁棒归一化到 [0, 1]，降低极端值的影响。"""
    values = np.asarray(values, dtype=np.float32)
    if values.size == 0:
        return values.copy()
    finite = np.isfinite(values)
    if not finite.any():
        return np.zeros_like(values, dtype=np.float32)
    low = float(np.percentile(values[finite], low_percentile))
    high = float(np.percentile(values[finite], high_percentile))
    if high <= low + 1e-8:
        return np.zeros_like(values, dtype=np.float32)
    normalized = (values - low) / (high - low)
    normalized[~finite] = 0.0
    return np.clip(normalized, 0.0, 1.0).astype(np.float32)


def _sobel_confidence_map(image):
    """计算 Sobel 梯度幅值，并按 95% 分位归一化为结构置信度图。"""
    import cv2

    image = _as_gray_float(image)
    grad_x = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3)
    return _robust_unit_interval(cv2.magnitude(grad_x, grad_y), 0.0, 95.0)


def _framework_scores(image0, image1, kpts0, kpts1, profile):
    """计算与模型无关的影像内容分数，支持单侧或双侧采样。"""
    policy = profile.framework_confidence_policy
    if "structure" in policy:
        from multi_model_registration.matching.postprocess import compute_structure_confidence_map

        map0 = compute_structure_confidence_map(image0, blur_ksize=profile.structure_blur)
        scores0 = sample_score_map(map0, kpts0)
        if policy == "structure":
            return np.asarray(scores0, dtype=np.float32)
        map1 = compute_structure_confidence_map(image1, blur_ksize=profile.structure_blur)
        scores1 = sample_score_map(map1, kpts1)
    elif "sobel" in policy:
        scores0 = sample_score_map(_sobel_confidence_map(image0), kpts0)
        if policy == "sobel":
            return np.asarray(scores0, dtype=np.float32)
        scores1 = sample_score_map(_sobel_confidence_map(image1), kpts1)
    else:
        raise ValueError(f"Unknown framework confidence policy: {policy}")

    # 双侧策略要求匹配点在两幅图中都具有结构信息。几何均值保持在 [0, 1]，
    # 任意一侧落在无纹理区域时都会明显降低该匹配的框架置信度。
    return np.sqrt(
        np.clip(scores0, 0.0, 1.0) * np.clip(scores1, 0.0, 1.0)
    ).astype(np.float32)


def _normalize_model_confidence(model_conf, valid, profile):
    """只归一化有效模型分数；无效位置保留 NaN，防止被误当成真实分数。"""
    values = np.asarray(model_conf, dtype=np.float32).reshape(-1)
    valid = np.asarray(valid, dtype=bool).reshape(-1) & np.isfinite(values)
    normalized = np.full(values.shape, np.nan, dtype=np.float32)
    selected = values[valid]
    if selected.size == 0 or profile.model_confidence_mode == "ignore":
        # ignore 表示即使模型返回了分数，框架也有意不使用它。
        return normalized, np.zeros_like(valid)

    method = profile.model_conf_normalizer
    if method == "identity":
        selected = np.clip(selected, 0.0, 1.0)
    elif method == "sigmoid":
        selected = 1.0 / (1.0 + np.exp(-np.clip(selected, -60.0, 60.0)))
    elif method in {"minmax", "inverse_minmax"}:
        lo = float(np.min(selected))
        hi = float(np.max(selected))
        if hi <= lo + 1e-8:
            # 常量分数没有排序能力，使用 0.5 作为中性值比全 0/全 1 更稳妥。
            selected = np.full_like(selected, 0.5, dtype=np.float32)
        else:
            selected = (selected - lo) / (hi - lo)
        if method == "inverse_minmax":
            selected = 1.0 - selected
    elif method == "percentile":
        selected = _robust_unit_interval(selected)
    else:
        raise ValueError(f"Unknown model confidence normalizer: {method}")

    if not profile.model_conf_higher_is_better and method != "inverse_minmax":
        selected = 1.0 - selected
    normalized[valid] = np.clip(selected, 0.0, 1.0)
    return normalized, valid


class ConfigurableConfidencePolicy:
    """根据 Profile 组合可选模型置信度与影像派生的框架置信度。"""

    def __init__(self, strategy):
        allowed = {"model_only", "framework_only", "auto_hybrid"}
        if strategy not in allowed:
            raise ValueError(
                f"Unsupported confidence_policy={strategy!r}. Allowed values: "
                "model_only, framework_only, auto_hybrid. For the former "
                "'structure'/'sobel' policies, use 'framework_only' and set "
                "framework_confidence_policy explicitly."
            )
        self.name = strategy
        self.uses_framework_confidence = strategy != "model_only"

    def initial_filter(self, model_conf, model_conf_valid, profile):
        """执行可选的模型置信度初筛；缺失分数按能力模式决定通过或报错。"""
        normalized, valid = _normalize_model_confidence(
            model_conf, model_conf_valid, profile
        )
        if profile.model_confidence_mode == "required" and not valid.all():
            missing = int((~valid).sum())
            raise RuntimeError(
                f"Profile {profile.name!r} requires model confidence, but {missing} "
                "match(es) did not provide it"
            )
        keep = np.ones(valid.shape, dtype=bool)
        if profile.use_model_conf_initial_filter:
            # optional/auto 模式下，无模型分数的位置保持 True，交给框架分数判断。
            keep[valid] = normalized[valid] > profile.model_conf_threshold
        return keep

    def score_matches(
        self,
        image0,
        image1,
        kpts0,
        kpts1,
        model_conf,
        model_conf_valid,
        profile,
    ):
        """计算模型分数、框架分数和最终 ranking_score。"""
        framework_conf = None
        if self.name != "model_only":
            framework_conf = _framework_scores(
                image0, image1, kpts0, kpts1, profile
            )
        return self.score_precomputed(
            model_conf,
            model_conf_valid,
            framework_conf,
            profile,
        )

    def score_precomputed(
        self,
        model_conf,
        model_conf_valid,
        framework_conf,
        profile,
    ):
        """融合 GPU 已采样的框架分数，不再需要完整 tile 影像。"""
        model_conf = np.asarray(model_conf, dtype=np.float32).reshape(-1)
        valid_input = np.asarray(model_conf_valid, dtype=bool).reshape(-1)
        if model_conf.shape != valid_input.shape:
            raise RuntimeError("model_conf and model_conf_valid must have the same shape")

        normalized_model, valid = _normalize_model_confidence(
            model_conf, valid_input, profile
        )
        if profile.model_confidence_mode == "required" and not valid.all():
            raise RuntimeError(
                f"Profile {profile.name!r} requires model confidence for every match"
            )

        if self.name == "model_only":
            # model_only 明确要求每个匹配都有真实模型分数，不允许静默回退。
            if not valid.all():
                raise RuntimeError("model_only confidence policy cannot rank missing confidence")
            framework_conf = np.zeros_like(model_conf, dtype=np.float32)
            ranking_score = normalized_model.copy()
        else:
            framework_conf = np.asarray(framework_conf, dtype=np.float32).reshape(-1)
            if framework_conf.shape != model_conf.shape:
                raise RuntimeError(
                    f"Framework confidence returned shape {framework_conf.shape}; "
                    f"expected {model_conf.shape}"
                )
            if self.name == "framework_only":
                # 模型分数可以存在，但最终排序完全由框架分数决定。
                ranking_score = framework_conf.copy()
            elif self.name == "auto_hybrid":
                # 先用框架分数作为逐点回退值，仅在模型分数有效的位置执行融合。
                ranking_score = framework_conf.copy()
                weight = float(profile.model_conf_weight)
                if profile.confidence_fusion == "weighted_mean":
                    # 加权算术平均允许高模型分数补偿较低的框架分数。
                    fused = (
                        weight * normalized_model[valid]
                        + (1.0 - weight) * framework_conf[valid]
                    )
                else:
                    # 加权几何平均对任一侧的低分更敏感，通常更保守。
                    fused = (
                        np.power(np.clip(normalized_model[valid], 0.0, 1.0), weight)
                        * np.power(
                            np.clip(framework_conf[valid], 0.0, 1.0),
                            1.0 - weight,
                        )
                    )
                ranking_score[valid] = fused
            else:
                raise ValueError(f"Unknown confidence policy: {self.name}")

        has_model_conf = bool(valid.any())
        return MatchScores(
            model_conf=normalized_model if has_model_conf else None,
            framework_conf=np.asarray(framework_conf, dtype=np.float32),
            ranking_score=np.asarray(ranking_score, dtype=np.float32),
            has_model_conf=has_model_conf,
        )
