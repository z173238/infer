# ==============================================================================
# Runtime device resolver for CUDA / ROCm / CPU
# ------------------------------------------------------------------------------
# PyTorch exposes both NVIDIA CUDA and AMD ROCm/HIP devices through the torch.cuda
# namespace.  Therefore ROCm is detected from torch.version.hip, while the runtime
# device string remains "cuda:<id>" for torch Tensor.to(...).
# ==============================================================================
from __future__ import annotations

import os
import platform
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence

import torch


_CPU_NAMES = {"cpu"}
_AUTO_NAMES = {"auto"}


@dataclass(frozen=True)
class RuntimeDevice:
    requested: str
    backend: str               # cpu / cuda / rocm
    device_string: str         # cpu / cuda:0
    torch_device: torch.device
    is_gpu: bool
    gpu_ids: List[int]
    torch_uses_cuda_namespace: bool
    platform: str

    @property
    def is_cpu(self) -> bool:
        return not self.is_gpu

    @property
    def is_rocm(self) -> bool:
        return self.backend == "rocm"

    @property
    def is_cuda(self) -> bool:
        return self.backend == "cuda"


def _norm(value, default="auto") -> str:
    if value is None:
        return default
    return str(value).strip().lower()


def _parse_gpu_ids(value: Optional[object], visible_count: int) -> List[int]:
    if visible_count <= 0:
        return []
    if value is None:
        return list(range(visible_count))
    if isinstance(value, str):
        if not value.strip():
            return list(range(visible_count))
        raw = [x.strip() for x in value.replace(";", ",").split(",") if x.strip()]
        ids = [int(x) for x in raw]
    elif isinstance(value, Iterable):
        ids = [int(x) for x in value]
    else:
        ids = [int(value)]
    invalid = [x for x in ids if x < 0 or x >= visible_count]
    if invalid:
        raise ValueError(
            f"Invalid GPU id(s) {invalid}; visible PyTorch device range is "
            f"0..{visible_count - 1}"
        )
    # 保持用户指定顺序，同时去重，避免在同一设备上创建重复模型副本。
    return list(dict.fromkeys(ids))


def get_torch_gpu_backend() -> str:
    """Return the compiled PyTorch GPU backend: rocm / cuda / cpu."""
    hip_version = getattr(torch.version, "hip", None)
    cuda_version = getattr(torch.version, "cuda", None)
    if hip_version:
        return "rocm"
    if cuda_version:
        return "cuda"
    return "cpu"


def resolve_runtime_device(
    device_request: Optional[object] = "auto",
    visible_devices: Optional[object] = None,
    config_gpu_ids: Optional[object] = None,
    quiet: bool = False,
) -> RuntimeDevice:
    """
    Resolve runtime device without assuming that every torch.cuda backend is NVIDIA.

    Rules:
    - DEVICE="cpu" is authoritative: no CUDA/ROCm device is touched by caller code.
    - ROCm PyTorch still uses torch.device("cuda:<id>") and torch.cuda APIs.
    - 只有 DEVICE="auto" 时允许回退 CPU。
    - GPU ids are indices inside the currently visible PyTorch device list.
    """
    requested = _norm(device_request, "auto")

    explicit_device_backend = None
    requested_device_id = None
    if requested.startswith("cuda:"):
        explicit_device_backend = "cuda"
        requested_device_id = int(requested.split(":", 1)[1])
    elif requested in {"cuda", "rocm"}:
        explicit_device_backend = requested
    elif requested not in _AUTO_NAMES | _CPU_NAMES:
        raise ValueError(f"Unsupported DEVICE value: {device_request!r}")

    if requested in _CPU_NAMES:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        info = RuntimeDevice(
            requested=requested,
            backend="cpu",
            device_string="cpu",
            torch_device=torch.device("cpu"),
            is_gpu=False,
            gpu_ids=[],
            torch_uses_cuda_namespace=False,
            platform=platform.system(),
        )
        if not quiet:
            print("[Device] Forced CPU backend. CUDA/ROCm dispatch is disabled by config.")
        return info

    # Apply visibility before first torch.cuda device count query when possible.
    if visible_devices is not None and str(visible_devices).strip() != "":
        os.environ["CUDA_VISIBLE_DEVICES"] = str(visible_devices)

    compiled_backend = get_torch_gpu_backend()
    has_torch_gpu = False
    visible_count = 0
    if compiled_backend in ("cuda", "rocm"):
        try:
            has_torch_gpu = bool(torch.cuda.is_available())
            visible_count = int(torch.cuda.device_count()) if has_torch_gpu else 0
        except Exception:
            has_torch_gpu = False
            visible_count = 0

    allow_cpu_fallback = requested in _AUTO_NAMES
    if not has_torch_gpu or visible_count <= 0:
        if not allow_cpu_fallback:
            raise RuntimeError(
                "GPU execution was explicitly requested but no usable PyTorch GPU "
                f"backend is available (DEVICE={requested}, "
                f"compiled={compiled_backend})."
            )
        info = RuntimeDevice(
            requested=requested,
            backend="cpu",
            device_string="cpu",
            torch_device=torch.device("cpu"),
            is_gpu=False,
            gpu_ids=[],
            torch_uses_cuda_namespace=False,
            platform=platform.system(),
        )
        if not quiet:
            print(f"[Device] No usable torch GPU backend found. Requested={requested}, compiled={compiled_backend}. Using CPU.")
        return info

    wanted_backends = {explicit_device_backend} if explicit_device_backend else set()
    if wanted_backends and compiled_backend not in wanted_backends:
        wanted = next(iter(wanted_backends))
        raise RuntimeError(
            f"Requested GPU backend={wanted}, but this PyTorch build provides "
            f"{compiled_backend}. Install the matching PyTorch build or use DEVICE='auto'."
        )

    if requested_device_id is not None:
        if config_gpu_ids is not None:
            raise ValueError("Specify a GPU either in DEVICE='cuda:N' or MATCHER_GPU_IDS, not both")
        config_gpu_ids = [requested_device_id]
    gpu_ids = _parse_gpu_ids(config_gpu_ids, visible_count)
    if not gpu_ids:
        raise ValueError("MATCHER_GPU_IDS resolved to an empty device list")

    first = gpu_ids[0]
    info = RuntimeDevice(
        requested=requested,
        backend=compiled_backend,
        device_string=f"cuda:{first}",
        torch_device=torch.device(f"cuda:{first}"),
        is_gpu=True,
        gpu_ids=gpu_ids,
        torch_uses_cuda_namespace=True,
        platform=platform.system(),
    )
    if not quiet:
        print(f"[Device] Backend={info.backend.upper()} via torch.cuda namespace | device={info.device_string} | GPUs={info.gpu_ids} | platform={info.platform}")
    return info


def runtime_gpu_enabled(device_request: Optional[object] = None) -> bool:
    """Cheap guard used before touching torch.cuda in CPU-forced runs."""
    if _norm(device_request, "auto") in _CPU_NAMES:
        return False
    try:
        return get_torch_gpu_backend() in ("cuda", "rocm") and bool(torch.cuda.is_available()) and torch.cuda.device_count() > 0
    except Exception:
        return False


def synchronize_and_empty_cache(device_ids: Optional[Sequence[int]] = None, enabled: bool = True, verbose: bool = False) -> None:
    if not enabled or not runtime_gpu_enabled("auto"):
        return
    try:
        if device_ids is None:
            device_ids = list(range(torch.cuda.device_count()))
        for dev_id in device_ids:
            try:
                with torch.cuda.device(int(dev_id)):
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                    if hasattr(torch.cuda, "ipc_collect"):
                        torch.cuda.ipc_collect()
            except Exception as e:
                if verbose:
                    print(f"[Device Warning] GPU cleanup failed on cuda:{dev_id}: {e}")
    except Exception:
        return
