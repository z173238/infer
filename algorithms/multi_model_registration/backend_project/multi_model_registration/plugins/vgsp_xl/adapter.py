"""MatchAnything-IR output adapter and mixed-precision inference wrapper."""

from __future__ import annotations

import torch

from multi_model_registration.matching.adapters.base import (
    BaseMatcherAdapter,
    empty_match_output,
    normalize_match_output,
)


def _modality_name(value, fallback="unknown"):
    if value is None:
        return fallback
    name = getattr(value, "name", value)
    name = str(name).strip().lower()
    if name in {"rgb", "optical"}:
        return "optical"
    if name == "sar":
        return "sar"
    if name == "uav":
        return "uav"
    return fallback


class VGSPXLAdapter(BaseMatcherAdapter):
    """Run VGSP-XL under AMP and expose its calibrated confidence directly."""

    def _autocast_dtype(self, device):
        settings = getattr(self.model, "_vgsp_inference_settings", {})
        requested = str(settings.get("inference_dtype", "bfloat16")).lower()
        if device.type != "cuda":
            return None
        if requested in {"bf16", "bfloat16"}:
            if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
                return torch.bfloat16
            return torch.float16
        if requested in {"fp16", "float16", "half"}:
            return torch.float16
        if requested in {"fp32", "float32", "none"}:
            return None
        raise ValueError(f"unsupported VGSP inference_dtype={requested!r}")

    @staticmethod
    def _merge_outputs(outputs):
        if len(outputs) == 1:
            return outputs[0]
        device = outputs[0]["mkpts0_f"].device
        nonempty = [item for item in outputs if len(item["mkpts0_f"]) > 0]
        if not nonempty:
            return {
                "mkpts0_f": torch.empty((0, 2), device=device),
                "mkpts1_f": torch.empty((0, 2), device=device),
                "model_conf": torch.empty((0,), device=device),
                "model_conf_valid": torch.empty((0,), dtype=torch.bool, device=device),
                "batch_indexes": torch.empty((0,), dtype=torch.long, device=device),
            }
        return {
            "mkpts0_f": torch.cat([item["mkpts0_f"] for item in nonempty], 0),
            "mkpts1_f": torch.cat([item["mkpts1_f"] for item in nonempty], 0),
            "model_conf": torch.cat([item["model_conf"] for item in nonempty], 0),
            "model_conf_valid": torch.cat(
                [item["model_conf_valid"] for item in nonempty], 0
            ),
            "batch_indexes": torch.cat(
                [item["batch_indexes"] for item in nonempty], 0
            ),
        }

    def forward(self, batch):
        if batch["image0"].size(0) == 0:
            return empty_match_output(batch)

        settings = getattr(self.model, "_vgsp_inference_settings", {})
        device = batch["image0"].device
        dtype = self._autocast_dtype(device)
        use_channels_last = bool(settings.get("channels_last", True)) and device.type == "cuda"
        batch_size = int(batch["image0"].shape[0])
        configured_microbatch = int(settings.get("model_microbatch_size", 4))
        # 0 or a negative value means: process the complete valid framework batch
        # in one model forward. Positive values cap the model-side microbatch.
        # The previous max(1, value) behavior accidentally turned 0 into 1, so
        # changing framework BATCH_SIZE could not increase activation memory or
        # CUDA kernel batch dimensions.
        microbatch = (
            batch_size
            if configured_microbatch <= 0
            else min(configured_microbatch, batch_size)
        )

        fallback0 = str(settings.get("default_modality0", "unknown"))
        fallback1 = str(settings.get("default_modality1", "unknown"))
        modality0 = _modality_name(self.runtime_config.get("TYPE_A", None), fallback0)
        modality1 = _modality_name(self.runtime_config.get("TYPE_B", None), fallback1)

        outputs = []
        for start in range(0, batch_size, microbatch):
            end = min(batch_size, start + microbatch)
            image0 = batch["image0"][start:end]
            image1 = batch["image1"][start:end]
            if use_channels_last:
                image0 = image0.contiguous(memory_format=torch.channels_last)
                image1 = image1.contiguous(memory_format=torch.channels_last)
            local_batch = {
                "image0": image0,
                "image1": image1,
                "modality0": modality0,
                "modality1": modality1,
            }
            with torch.autocast(
                device_type=device.type,
                dtype=dtype or torch.float32,
                enabled=dtype is not None,
            ):
                source = self.model(local_batch)
            source = dict(source)
            # Convert microbatch-local indexes to indexes in the valid framework batch.
            source["batch_indexes"] = source["batch_indexes"].long() + start
            outputs.append(source)

        source = self._merge_outputs(outputs)
        if source.get("model_conf") is None:
            raise RuntimeError("VGSP-XL output is missing calibrated model_conf")
        if source.get("batch_indexes") is None:
            raise RuntimeError("VGSP-XL output is missing batch_indexes")

        # CompactHostBufferPool stores float32. Converting here prevents bf16
        # host/numpy incompatibility and keeps the common compaction path exact.
        source["mkpts0_f"] = source["mkpts0_f"].float()
        source["mkpts1_f"] = source["mkpts1_f"].float()
        source["model_conf"] = source["model_conf"].float()
        return normalize_match_output(source, batch)
