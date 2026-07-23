"""模型输出适配器的公共契约与批次索引归一化逻辑。"""

import torch


class BaseMatcherAdapter(torch.nn.Module):
    """所有模型 Adapter 的最小基类。"""
    def __init__(self, model, runtime_config):
        super().__init__()
        self.model = model
        self.runtime_config = runtime_config

    def forward(self, batch):
        raise NotImplementedError


def normalize_match_output(source, batch):
    """把模型私有输出统一为关键点、可选置信度和全局批次索引。"""
    mkpts0 = source.get("mkpts0_f")
    mkpts1 = source.get("mkpts1_f")
    if mkpts0 is None or mkpts1 is None:
        raise RuntimeError("Matcher output must contain mkpts0_f and mkpts1_f")
    if len(mkpts0) != len(mkpts1):
        raise RuntimeError("Matcher returned different mkpts0_f/mkpts1_f lengths")

    source_conf = source.get("model_conf")
    if source_conf is None:
        source_conf = source.get("mconf")
    if source_conf is None:
        # 数值张量使用 0 只是为了支持 DataParallel 聚合；有效性完全由
        # model_conf_valid 表达，后续绝不能把这些 0 当成真实模型分数。
        model_conf = torch.zeros(len(mkpts0), dtype=torch.float32, device=mkpts0.device)
        model_conf_valid = torch.zeros(len(mkpts0), dtype=torch.bool, device=mkpts0.device)
    else:
        model_conf = source_conf.reshape(-1).to(dtype=torch.float32)
        source_valid = source.get("model_conf_valid")
        if source_valid is None:
            model_conf_valid = torch.ones(
                len(mkpts0), dtype=torch.bool, device=mkpts0.device
            )
        else:
            model_conf_valid = source_valid.reshape(-1).to(
                device=mkpts0.device, dtype=torch.bool
            )
    if len(model_conf) != len(mkpts0):
        raise RuntimeError("Matcher returned an mconf length that does not match keypoints")
    if len(model_conf_valid) != len(mkpts0):
        raise RuntimeError(
            "Matcher returned a model_conf_valid length that does not match keypoints"
        )

    # 兼容不同模型常用的批次索引字段名，最终统一为 batch_indexes。
    local_idx = None
    for key in ("batch_indexes", "b_ids", "batch_ids", "m_bids"):
        if key in source:
            local_idx = source[key]
            break

    if local_idx is None:
        if batch["image0"].shape[0] > 1:
            raise RuntimeError("Matcher output is missing a batch index field")
        local_idx = torch.zeros(len(mkpts0), dtype=torch.long, device=mkpts0.device)
    local_idx = local_idx.reshape(-1).long()
    if len(local_idx) != len(mkpts0):
        raise RuntimeError("Matcher batch index length does not match keypoints")

    global_indices = batch.get("global_indices")
    if global_indices is not None and len(local_idx) > 0:
        # DataParallel/异步多卡可能重新切分 batch，这里恢复原始全局序号。
        flat_global_indices = global_indices.reshape(-1)
        if local_idx.min().item() < 0 or local_idx.max().item() >= len(flat_global_indices):
            raise RuntimeError("Matcher returned an out-of-range local batch index")
        real_batch_idx = flat_global_indices[local_idx]
    else:
        real_batch_idx = local_idx

    return {
        "mkpts0_f": mkpts0,
        "mkpts1_f": mkpts1,
        "model_conf": model_conf,
        "model_conf_valid": model_conf_valid,
        "batch_indexes": real_batch_idx.reshape(-1),
    }


def empty_match_output(batch):
    """返回形状完整的空结果，保证单卡、多卡和异步路径使用同一契约。"""
    device = batch["image0"].device
    return {
        "mkpts0_f": torch.empty((0, 2), device=device),
        "mkpts1_f": torch.empty((0, 2), device=device),
        "model_conf": torch.empty((0,), device=device),
        "model_conf_valid": torch.empty((0,), dtype=torch.bool, device=device),
        "batch_indexes": torch.empty((0,), dtype=torch.long, device=device),
    }
