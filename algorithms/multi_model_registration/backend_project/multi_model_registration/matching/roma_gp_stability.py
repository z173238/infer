"""
Runtime stability patch for ROMA GP posterior.

This file intentionally avoids importing ROMA by module path.  Some local
installations import the same source as `roma.models.matcher`, while others keep
it under `multi_model_registration.plugins.matchanything_roma.model.third_party.ROMA...`; patching by import path is therefore brittle.
Instead, we patch the actual GP module instances already attached to the loaded
model.
"""

import types
import threading
import uuid
import warnings
from collections import Counter

import torch
from einops import rearrange


class _RomaGPThreadStats:
    def __init__(self):
        self.counts = Counter()
        self.devices = Counter()

    def record(self, event, device):
        backend = "cpu"
        if str(device).startswith("cuda"):
            backend = "rocm" if getattr(torch.version, "hip", None) else "cuda"
        self.counts[event] += 1
        self.devices[f"{backend}:{device}"] += 1


class _RomaGPSolveStats:
    def __init__(self):
        self._registration_lock = threading.Lock()
        self._thread_stats = []

    def register(self, thread_stats):
        # 每个任务/线程只注册一次；forward 热路径之后只更新线程私有 Counter。
        with self._registration_lock:
            self._thread_stats.append(thread_stats)

    def snapshot(self):
        with self._registration_lock:
            registered = list(self._thread_stats)
        counts = Counter()
        devices = Counter()
        for thread_stats in registered:
            counts.update(thread_stats.counts)
            devices.update(thread_stats.devices)
        return {
            "solve_success": int(counts["solve_success"]),
            "jitter_retry_count": int(counts["jitter_retry_count"]),
            "pinv_fallback_count": int(counts["pinv_fallback_count"]),
            "hard_failure_count": int(counts["hard_failure_count"]),
            "devices": dict(devices),
        }


_STATS_LOCK = threading.Lock()
_STATS_BY_TOKEN = {}
_TOKEN_BY_RUNTIME_ID = {}
_THREAD_STATS = threading.local()


def _stats_for_runtime(runtime_config):
    runtime_id = id(runtime_config)
    with _STATS_LOCK:
        token = _TOKEN_BY_RUNTIME_ID.get(runtime_id)
        if token is None:
            token = uuid.uuid4().hex
            _TOKEN_BY_RUNTIME_ID[runtime_id] = token
            _STATS_BY_TOKEN[token] = _RomaGPSolveStats()
        return token, _STATS_BY_TOKEN[token]


def _record_gp_event(module, event, device):
    token = getattr(module, "_mair_gp_stats_token", None)
    if token is None:
        return
    local_stats = getattr(_THREAD_STATS, "by_token", None)
    if local_stats is None:
        local_stats = {}
        _THREAD_STATS.by_token = local_stats
    thread_stats = local_stats.get(token)
    if thread_stats is None:
        with _STATS_LOCK:
            task_stats = _STATS_BY_TOKEN.get(token)
            active_tokens = set(_STATS_BY_TOKEN)
        if task_stats is None:
            return
        # 长期复用的 worker 在下一任务首次记录时清除已结束任务的 token。
        for stale_token in tuple(local_stats):
            if stale_token not in active_tokens:
                local_stats.pop(stale_token, None)
        thread_stats = _RomaGPThreadStats()
        task_stats.register(thread_stats)
        local_stats[token] = thread_stats
    thread_stats.record(event, device)


def pop_roma_gp_stats(runtime_config):
    """返回并清理本任务统计；模型副本只保存可 deepcopy 的 token。"""
    runtime_id = id(runtime_config)
    with _STATS_LOCK:
        token = _TOKEN_BY_RUNTIME_ID.pop(runtime_id, None)
        stats = _STATS_BY_TOKEN.pop(token, None) if token is not None else None
    local_stats = getattr(_THREAD_STATS, "by_token", None)
    if local_stats is not None and token is not None:
        local_stats.pop(token, None)
    return stats.snapshot() if stats is not None else None


def _get_config_value(runtime_config, name, default):
    return default if runtime_config is None else runtime_config.get(name, default)


def _should_use_cpu_for_gp(device, runtime_config):
    backend = str(
        _get_config_value(runtime_config, "ROMA_GP_SOLVE_BACKEND", "AUTO")
    ).upper()
    if backend == "CPU":
        return True
    if backend == "GPU":
        return False
    # AUTO: only move the small GP linear solve to CPU on HIP/ROCm-like builds,
    # where torch.linalg.inv/solve may hit hipBLAS errors on Windows/local stacks.
    hip_version = getattr(torch.version, "hip", None)
    return bool(hip_version) and str(device).startswith("cuda")


def _eye(n, device, dtype):
    return torch.eye(n, device=device, dtype=dtype)


def _solve_psd_system(K_yy, rhs, module, runtime_config, prefer_cpu=False):
    """Solve K_yy @ X = rhs with small diagonal jitter retries.

    This is mathematically equivalent to `torch.linalg.inv(K_yy).matmul(rhs)`,
    but is numerically and backend-wise safer than materialising the inverse.
    """
    orig_device = K_yy.device
    orig_dtype = K_yy.dtype

    compute_on_cpu = prefer_cpu and K_yy.is_cuda
    if compute_on_cpu:
        K_work = K_yy.detach().float().cpu()
        rhs_work = rhs.detach().float().cpu()
    else:
        K_work = K_yy.float() if K_yy.dtype in (torch.float16, torch.bfloat16) else K_yy
        rhs_work = rhs.float() if rhs.dtype in (torch.float16, torch.bfloat16) else rhs

    n = K_work.shape[-1]
    eye = _eye(n, K_work.device, K_work.dtype)[None, :, :]

    jitter = float(_get_config_value(runtime_config, "ROMA_GP_SOLVE_JITTER", 1e-6))
    max_tries = int(_get_config_value(runtime_config, "ROMA_GP_SOLVE_MAX_TRIES", 4))
    pinv_fallback = bool(
        _get_config_value(runtime_config, "ROMA_GP_PINV_FALLBACK", True)
    )

    last_error = None
    for attempt in range(max(1, max_tries)):
        try:
            if attempt == 0:
                K_try = K_work
            else:
                _record_gp_event(module, "jitter_retry_count", K_work.device)
                K_try = K_work + (jitter * (10 ** (attempt - 1))) * eye
            sol = torch.linalg.solve(K_try, rhs_work)
            if compute_on_cpu:
                sol = sol.to(device=orig_device, dtype=orig_dtype, non_blocking=False)
            elif sol.dtype != orig_dtype:
                sol = sol.to(dtype=orig_dtype)
            _record_gp_event(module, "solve_success", K_work.device)
            return sol
        except Exception as exc:
            last_error = exc

    if pinv_fallback:
        _record_gp_event(module, "pinv_fallback_count", K_work.device)
        try:
            sol = torch.linalg.pinv(K_work).matmul(rhs_work)
            if compute_on_cpu:
                sol = sol.to(device=orig_device, dtype=orig_dtype, non_blocking=False)
            elif sol.dtype != orig_dtype:
                sol = sol.to(dtype=orig_dtype)
            return sol
        except Exception as exc:
            last_error = exc

    _record_gp_event(module, "hard_failure_count", K_work.device)
    raise last_error


def _stable_gp_forward(self, x, y, **kwargs):
    runtime_config = getattr(self, "_mair_runtime_config", None)
    b, c, h1, w1 = x.shape
    b, c, h2, w2 = y.shape
    f = self.get_pos_enc(y)
    b, d, h2, w2 = f.shape

    x, y, f = self.reshape(x.float()), self.reshape(y.float()), self.reshape(f)
    K_xx = self.K(x, x)
    K_yy = self.K(y, y)
    K_xy = self.K(x, y)
    K_yx = K_xy.permute(0, 2, 1)

    n = h2 * w2
    eye = torch.eye(n, device=x.device, dtype=K_yy.dtype)[None, :, :]
    sigma_noise = self.sigma_noise * eye

    with warnings.catch_warnings():
        K_yy = K_yy + sigma_noise
        with torch.no_grad():
            diag_mask = torch.eye(n, device=x.device, dtype=torch.bool).repeat(b, 1, 1)
            K_yy_diag_zeromask = (K_yy[diag_mask] == 0).reshape(b, -1)
        K_yy = K_yy + self.sigma_noise * K_yy_diag_zeromask[..., None] * eye

        prefer_cpu = _should_use_cpu_for_gp(x.device, runtime_config)
        solved_f = _solve_psd_system(
            K_yy, f, self, runtime_config, prefer_cpu=prefer_cpu
        )
        solved_K_yx = None if self.no_cov else _solve_psd_system(
            K_yy, K_yx, self, runtime_config, prefer_cpu=prefer_cpu
        )

    mu_x = K_xy.matmul(solved_f)
    mu_x = rearrange(mu_x, "b (h w) d -> b d h w", h=h1, w=w1)

    if not self.no_cov:
        cov_x = K_xx - K_xy.matmul(solved_K_yx)
        cov_x = rearrange(cov_x, "b (h w) (r c) -> b h w r c", h=h1, w=w1, r=h1, c=w1)
        local_cov_x = self.get_local_cov(cov_x)
        local_cov_x = rearrange(local_cov_x, "b h w K -> b K h w")
        gp_feats = torch.cat((mu_x, local_cov_x), dim=1)
    else:
        gp_feats = mu_x
    return gp_feats


def _looks_like_roma_gp(module):
    # Avoid relying on module import path.  ROMA GP has these methods/attrs.
    return (
        module.__class__.__name__ == "GP"
        and hasattr(module, "K")
        and hasattr(module, "sigma_noise")
        and hasattr(module, "get_pos_enc")
        and hasattr(module, "get_local_cov")
        and hasattr(module, "reshape")
    )


def patch_roma_gp_modules(root_model, runtime_config):
    """Patch all ROMA GP instances under `root_model` in-place.

    Returns the number of patched modules.  Safe to call multiple times.
    """
    patched = 0
    stats_token, _ = _stats_for_runtime(runtime_config)
    verbose = bool(
        _get_config_value(runtime_config, "ROMA_GP_STABILITY_VERBOSE", False)
    )

    for module in root_model.modules():
        if not _looks_like_roma_gp(module):
            continue
        if getattr(module, "_mair_gp_stability_patched", False):
            module._mair_runtime_config = runtime_config
            module._mair_gp_stats_token = stats_token
            continue
        module.forward = types.MethodType(_stable_gp_forward, module)
        module._mair_runtime_config = runtime_config
        module._mair_gp_stats_token = stats_token
        module._mair_gp_stability_patched = True
        patched += 1

    if verbose:
        backend = str(
            _get_config_value(runtime_config, "ROMA_GP_SOLVE_BACKEND", "AUTO")
        ).upper()
        print(f"[ROMA GP Stability] Patched {patched} GP module(s). backend={backend}")
    return patched
