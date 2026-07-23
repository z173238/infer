"""匹配模型的统一输入转换。

tile loader 可以返回 uint8（节省共享内存）或已经标准化的 float32；所有推理
路径都必须从这里进入，避免单卡、多卡和回归路径各自实现一套除 255 逻辑。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class PreparedMatcherBatch:
    """剔除无效 tile 后的模型输入及原始 batch 索引映射。"""

    image0: torch.Tensor
    image1: torch.Tensor
    global_indices: torch.Tensor
    original_batch_size: int
    tile_valid: torch.Tensor


def prepare_matcher_input(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    """把输入移动到目标设备，并统一为模型需要的 float32 ``[0, 1]``。

    uint8 使用与旧实现相同的 float32 乘法常量，保证 0..255 的映射逐值一致；
    已经是 float32 的输入不会再次缩放。
    """

    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"matcher input must be torch.Tensor, got {type(tensor)!r}")

    non_blocking = device.type == "cuda"
    if tensor.dtype == torch.uint8:
        result = tensor.to(device=device, dtype=torch.float32, non_blocking=non_blocking)
        return result.mul_(1.0 / 255.0)
    if tensor.dtype != torch.float32:
        return tensor.to(device=device, dtype=torch.float32, non_blocking=non_blocking)
    return tensor.to(device=device, non_blocking=non_blocking)


def prepare_valid_matcher_batch(
    image0: torch.Tensor,
    image1: torch.Tensor,
    tile_valid: torch.Tensor,
    device: torch.device,
) -> PreparedMatcherBatch:
    """只把有效 tile 送入模型，同时保留原始 batch 的全局索引。"""

    valid_cpu = tile_valid.reshape(-1).to(device="cpu", dtype=torch.bool)
    original_batch_size = int(valid_cpu.numel())
    if int(image0.shape[0]) != original_batch_size or int(image1.shape[0]) != original_batch_size:
        raise RuntimeError("tile_valid length must match both matcher input batches")

    valid_indices_cpu = torch.nonzero(valid_cpu, as_tuple=False).flatten()
    if valid_indices_cpu.numel() == original_batch_size:
        compact0_cpu = image0
        compact1_cpu = image1
    else:
        compact0_cpu = image0.index_select(0, valid_indices_cpu)
        compact1_cpu = image1.index_select(0, valid_indices_cpu)

    compact0 = prepare_matcher_input(compact0_cpu, device)
    compact1 = prepare_matcher_input(compact1_cpu, device)
    global_indices = valid_indices_cpu.to(
        device=device,
        dtype=torch.long,
        non_blocking=device.type == "cuda",
    )
    return PreparedMatcherBatch(
        image0=compact0,
        image1=compact1,
        global_indices=global_indices,
        original_batch_size=original_batch_size,
        tile_valid=valid_cpu,
    )


def empty_matcher_predictions(reference: torch.Tensor) -> dict:
    """构造无需调用模型/Adapter即可进入统一压缩路径的空输出。"""
    return {
        "mkpts0_f": reference.new_empty((0, 2), dtype=torch.float32),
        "mkpts1_f": reference.new_empty((0, 2), dtype=torch.float32),
        "model_conf": reference.new_empty((0,), dtype=torch.float32),
        "model_conf_valid": reference.new_empty((0,), dtype=torch.bool),
        "batch_indexes": reference.new_empty((0,), dtype=torch.long),
    }


__all__ = [
    "PreparedMatcherBatch",
    "empty_matcher_predictions",
    "prepare_matcher_input",
    "prepare_valid_matcher_batch",
]
