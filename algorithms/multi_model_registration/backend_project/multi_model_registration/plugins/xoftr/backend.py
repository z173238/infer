"""XoFTR 模型构建、推理配置和权重加载 Backend。"""

from multi_model_registration.matching.backends.base import (
    BaseMatcherBackend,
    checkpoint_file_metadata,
    resolve_checkpoint_path,
)


class XoFTRBackend(BaseMatcherBackend):
    """只封装 XoFTR 的模型生命周期，不参与通用匹配后处理。"""
    name = "xoftr"
    implementation = "multi_model_registration.plugins.xoftr.model"

    def build_model(self, profile, runtime_config):
        import torch

        from multi_model_registration.plugins.xoftr.model import XoFTR, default_xoftr_config

        checkpoint = resolve_checkpoint_path(profile.checkpoint)
        size, sha12 = checkpoint_file_metadata(checkpoint)

        model_config = default_xoftr_config()
        # 官方 640 px 权重使用粗匹配阈值 0.3、精匹配阈值 0.1。
        # 只有 Profile 明确开启模型初筛时，才用 model_conf_threshold 覆盖粗阈值。
        if profile.use_model_conf_initial_filter:
            model_config["match_coarse"]["thr"] = profile.model_conf_threshold

        model = XoFTR(config=model_config)
        try:
            payload = torch.load(
                # 官方文件是 Lightning checkpoint，除了张量还包含少量元数据；
                # 这里加载的是 Profile 指向的本地可信权重。
                str(checkpoint), map_location="cpu", weights_only=False
            )
        except TypeError:
            payload = torch.load(str(checkpoint), map_location="cpu")

        top_keys = tuple(payload.keys()) if isinstance(payload, dict) else ()
        state_dict = (
            payload.get("state_dict", payload)
            if isinstance(payload, dict)
            else payload
        )
        load_result = model.load_state_dict(
            state_dict, strict=profile.strict_checkpoint
        )
        model.eval()

        print(f"[Matcher Plugin] Checkpoint size   : {size} bytes")
        print(f"[Matcher Plugin] Checkpoint SHA256 : {sha12}")
        print(f"[Matcher Plugin] Checkpoint keys   : {top_keys or '<raw state_dict>'}")
        print(f"[Matcher Plugin] Strict load       : {profile.strict_checkpoint}")
        print(
            "[Matcher Plugin] State dict result : "
            f"missing={list(load_result.missing_keys)}, "
            f"unexpected={list(load_result.unexpected_keys)}"
        )
        return model
