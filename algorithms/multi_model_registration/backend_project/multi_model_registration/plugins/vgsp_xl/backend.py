"""VGSP-XL model construction, exact checkpoint validation and GPU setup."""

from __future__ import annotations

from dataclasses import fields
import json
from pathlib import Path
from typing import Any

from multi_model_registration.matching.backends.base import (
    BaseMatcherBackend,
    BackendCapabilities,
    checkpoint_file_metadata,
    project_root,
    resolve_checkpoint_path,
)


class VGSPXLBackend(BaseMatcherBackend):
    name = "vgsp_xl"
    implementation = "multi_model_registration.plugins.vgsp_xl.model"
    capabilities = BackendCapabilities(
        supports_batch=True,
        supports_async_multi_gpu=True,
        clone_modes=("deepcopy", "rebuild"),
    )

    @staticmethod
    def _decode_settings(profile) -> dict[str, Any]:
        raw = profile.model_config
        if raw is None:
            return {}
        if not isinstance(raw, str):
            raise TypeError("VGSP profile model_config must be an inline JSON string")
        try:
            value = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError("VGSP profile model_config contains invalid JSON") from exc
        if not isinstance(value, dict):
            raise TypeError("VGSP profile model_config JSON must decode to an object")
        return value

    @staticmethod
    def _resolve_first(candidates, *, kind: str) -> Path:
        root = project_root()
        checked = []
        for value in candidates or ():
            path = Path(value).expanduser()
            if not path.is_absolute():
                path = root / path
            path = path.resolve()
            checked.append(str(path))
            if kind == "directory" and path.is_dir():
                return path
            if kind == "dinov3_repo" and path.is_dir() and (path / "hubconf.py").is_file():
                return path
            if kind == "file" and path.is_file():
                return path
        raise FileNotFoundError(
            f"VGSP-XL could not resolve required {kind}; checked: " + ", ".join(checked)
        )

    @staticmethod
    def _configure_torch(settings: dict[str, Any]) -> None:
        import torch

        allow_tf32 = bool(settings.get("allow_tf32", True))
        if hasattr(torch.backends, "cuda"):
            torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.allow_tf32 = allow_tf32
            torch.backends.cudnn.benchmark = bool(settings.get("cudnn_benchmark", True))
        precision = str(settings.get("float32_matmul_precision", "high"))
        if hasattr(torch, "set_float32_matmul_precision"):
            torch.set_float32_matmul_precision(precision)

    @staticmethod
    def _load_payload(path: Path):
        import torch

        try:
            value = torch.load(str(path), map_location="cpu", weights_only=False)
        except TypeError:
            value = torch.load(str(path), map_location="cpu")
        if not isinstance(value, dict):
            raise TypeError(f"VGSP checkpoint must contain a dictionary: {path}")
        return value

    @staticmethod
    def _strip_module_prefix(state: dict) -> dict:
        if state and all(str(key).startswith("module.") for key in state):
            return {str(key)[7:]: value for key, value in state.items()}
        return state

    def build_model(self, profile, runtime_config):
        from multi_model_registration.plugins.vgsp_xl.model.matcher_xl import (
            VGSPMatcherXLConfig,
            VGSPMatcherXLHybrid,
        )

        checkpoint = resolve_checkpoint_path(profile.checkpoint)
        size, sha12 = checkpoint_file_metadata(checkpoint)
        payload = self._load_payload(checkpoint)

        architecture = payload.get("architecture_name")
        if architecture not in (None, "vgsp_xl_hybrid"):
            raise RuntimeError(
                f"checkpoint architecture is {architecture!r}, expected 'vgsp_xl_hybrid'"
            )
        format_version = payload.get("checkpoint_format_version")
        if format_version is not None and int(format_version) != 3:
            raise RuntimeError(
                f"unsupported VGSP-XL checkpoint format {format_version!r}; expected version 3"
            )

        settings = self._decode_settings(profile)
        self._configure_torch(settings)

        raw_config = dict(payload.get("model_config") or {})
        raw_config.pop("model_name", None)
        allowed = {item.name for item in fields(VGSPMatcherXLConfig)}
        unknown = sorted(set(raw_config) - allowed)
        if unknown:
            raise RuntimeError(
                "VGSP checkpoint contains unknown model_config fields: " + ", ".join(unknown)
            )

        # Chunk-size overrides preserve the mathematical result while producing
        # fewer, larger CUDA launches. Accuracy-related thresholds remain those
        # saved in the checkpoint unless explicitly listed in the canonical profile.
        for key in (
            "local_correlation_chunk_size",
            "fullres_sfoc_chunk_size",
            "fullres_sfoc_top_k",
        ):
            if key in settings:
                raw_config[key] = settings[key]

        enable_dinov3 = bool(raw_config.get("enable_dinov3", False))
        if enable_dinov3:
            dino_repo = self._resolve_first(
                settings.get("dinov3_repo_candidates"), kind="dinov3_repo"
            )
            dino_weight = self._resolve_first(
                settings.get("dinov3_weight_candidates"), kind="file"
            )
            raw_config["dinov3_repo_path"] = str(dino_repo)
            raw_config["dinov3_weight_path"] = str(dino_weight)

        if "dinov3_intermediate_layers" in raw_config:
            raw_config["dinov3_intermediate_layers"] = tuple(
                int(value) for value in raw_config["dinov3_intermediate_layers"]
            )

        config = VGSPMatcherXLConfig(**raw_config)
        model = VGSPMatcherXLHybrid(config)

        state = payload.get("model", payload.get("state_dict", payload))
        if not isinstance(state, dict):
            raise TypeError("VGSP checkpoint model state must be a dictionary")
        state = self._strip_module_prefix(state)
        incompatible = model.load_state_dict(state, strict=False)

        allowed_missing_prefixes = (
            ("dinov3.backbone.",) if config.enable_dinov3 and config.dinov3_freeze == "all" else ()
        )
        disallowed_missing = [
            key
            for key in incompatible.missing_keys
            if not any(key.startswith(prefix) for prefix in allowed_missing_prefixes)
        ]
        if profile.strict_checkpoint and (disallowed_missing or incompatible.unexpected_keys):
            raise RuntimeError(
                "VGSP checkpoint state is incompatible: "
                f"missing={disallowed_missing}, unexpected={list(incompatible.unexpected_keys)}"
            )

        expected_dino_sha = payload.get("dinov3_weight_sha256")
        actual_dino_sha = getattr(getattr(model, "dinov3", None), "weight_sha256", None)
        if expected_dino_sha and actual_dino_sha and expected_dino_sha != actual_dino_sha:
            raise RuntimeError(
                "DINOv3 weight SHA256 differs from the weight used to train this checkpoint"
            )

        model._vgsp_inference_settings = settings
        model.eval()

        print(f"[Matcher Plugin] VGSP checkpoint size   : {size} bytes")
        print(f"[Matcher Plugin] VGSP checkpoint SHA256 : {sha12}")
        print(f"[Matcher Plugin] DINOv3 enabled          : {config.enable_dinov3}")
        if config.enable_dinov3:
            print(f"[Matcher Plugin] DINOv3 repo             : {config.dinov3_repo_path}")
            print(f"[Matcher Plugin] DINOv3 weight           : {config.dinov3_weight_path}")
        print(
            "[Matcher Plugin] Inference policy       : "
            f"dtype={settings.get('inference_dtype', 'bfloat16')}, "
            f"channels_last={bool(settings.get('channels_last', True))}, "
            f"local_chunk={config.local_correlation_chunk_size}, "
            f"fullres_chunk={config.fullres_sfoc_chunk_size}"
        )
        return model

    def clone_for_device(
        self,
        adapter,
        device,
        profile,
        runtime_config,
        adapter_factory=None,
    ):
        import torch

        replica = super().clone_for_device(
            adapter,
            device,
            profile,
            runtime_config,
            adapter_factory=adapter_factory,
        )
        settings = getattr(replica.model, "_vgsp_inference_settings", {})
        if bool(settings.get("channels_last", True)) and torch.device(device).type == "cuda":
            replica.model.to(memory_format=torch.channels_last)
        replica.eval()
        return replica
