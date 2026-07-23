from multi_model_registration.matching.backends.base import (
    BaseMatcherBackend,
    checkpoint_file_metadata,
    resolve_checkpoint_path,
    resolve_profile_path,
)


class MatchAnythingRomaBackend(BaseMatcherBackend):
    name = "matchanything_roma"
    implementation = "multi_model_registration.plugins.matchanything_roma.model.third_party.ROMA.roma.matchanything_roma_model"

    def build_model(self, profile, runtime_config):
        from multi_model_registration.matching.model_config import merge_from_python_file
        from multi_model_registration.plugins.matchanything_roma.model.src.config.default import get_cfg_defaults
        from multi_model_registration.plugins.matchanything_roma.model.src.lightning.lightning_loftr import PL_LoFTR

        checkpoint = resolve_checkpoint_path(profile.checkpoint)
        model_config = resolve_profile_path(profile.model_config)
        size, sha12 = checkpoint_file_metadata(checkpoint)
        if model_config is None or not model_config.is_file():
            raise FileNotFoundError(f"MatchAnything model config not found: {model_config}")

        cfg = get_cfg_defaults()
        merge_from_python_file(cfg, str(model_config))
        cfg.METHOD = "matchanything_roma"
        cfg.LOFTR.MATCH_COARSE.THR = (
            profile.model_conf_threshold
            if profile.use_model_conf_initial_filter
            else 0.0
        )
        if cfg.LOFTR.COARSE.ROPE:
            cfg.LOFTR.COARSE.NPE = [runtime_config.tile_size] * 4

        module = PL_LoFTR(
            cfg,
            pretrained_ckpt=str(checkpoint),
            test_mode=True,
            strict_checkpoint=profile.strict_checkpoint,
        )
        model = module.matcher
        model.eval()

        load_result = getattr(module, "checkpoint_load_result", None)
        print(f"[Matcher Plugin] Model config      : {model_config}")
        print(f"[Matcher Plugin] Checkpoint size   : {size} bytes")
        print(f"[Matcher Plugin] Checkpoint SHA256 : {sha12}")
        print(
            "[Matcher Plugin] Checkpoint keys   : "
            f"{getattr(module, 'checkpoint_top_level_keys', '<unknown>')}"
        )
        print(f"[Matcher Plugin] Strict load       : {profile.strict_checkpoint}")
        if load_result is not None:
            print(
                "[Matcher Plugin] State dict result : "
                f"missing={list(load_result.missing_keys)}, "
                f"unexpected={list(load_result.unexpected_keys)}"
            )
        return model
