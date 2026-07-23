import copy

from multi_model_registration.matching.backends.base import (
    BaseMatcherBackend,
    checkpoint_file_metadata,
    resolve_checkpoint_path,
)


class LoFTRIRBackend(BaseMatcherBackend):
    name = "loftr_ir"
    implementation = "multi_model_registration.plugins.loftr_ir.model"

    def build_model(self, profile, runtime_config):
        import torch

        from multi_model_registration.plugins.loftr_ir.model import LoFTR, default_cfg

        checkpoint = resolve_checkpoint_path(profile.checkpoint)
        size, sha12 = checkpoint_file_metadata(checkpoint)
        model_cfg = copy.deepcopy(default_cfg)
        model_cfg["match_coarse"]["thr"] = (
            profile.model_conf_threshold
            if profile.use_model_conf_initial_filter
            else 0.0
        )
        model = LoFTR(config=model_cfg)

        payload = torch.load(str(checkpoint), map_location="cpu")
        top_keys = tuple(payload.keys()) if isinstance(payload, dict) else ()
        top_keys_display = top_keys[:20]
        if len(top_keys) > len(top_keys_display):
            top_keys_display = top_keys_display + (f"... +{len(top_keys) - 20} more",)
        state_dict = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
        load_result = model.load_state_dict(state_dict, strict=profile.strict_checkpoint)
        model.eval()

        print(f"[Matcher Plugin] Checkpoint size   : {size} bytes")
        print(f"[Matcher Plugin] Checkpoint SHA256 : {sha12}")
        print(f"[Matcher Plugin] Checkpoint keys   : {top_keys_display or '<raw state_dict>'}")
        print(f"[Matcher Plugin] Strict load       : {profile.strict_checkpoint}")
        print(
            "[Matcher Plugin] State dict result : "
            f"missing={list(load_result.missing_keys)}, "
            f"unexpected={list(load_result.unexpected_keys)}"
        )
        return model
