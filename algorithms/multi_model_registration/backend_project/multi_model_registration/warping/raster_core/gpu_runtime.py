"""Warp GPU 设备、资源槽与显存生命周期。"""

import gc
import queue
import threading
import time
import torch
import torch.nn.functional as F

_CUDA_BASELINE_TOLERANCE_BYTES = 64 * 1024 * 1024

def _mair_resolve_warp_devices(runtime_device, runtime_config):
    if runtime_device is None or not runtime_device.is_gpu:
        return []
    try:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "Warp runtime resolved a GPU device, but torch.cuda is unavailable"
            )
        visible_count = int(torch.cuda.device_count())
    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError("Failed to enumerate Warp GPU devices") from exc
    if visible_count <= 0:
        raise RuntimeError(
            "Warp runtime resolved a GPU device, but no visible GPU was found"
        )

    gpu_ids = runtime_config.get("WARP_GPU_IDS")
    if gpu_ids is None:
        gpu_ids = runtime_device.gpu_ids

    if gpu_ids is None:
        resolved = list(range(visible_count))
    else:
        if isinstance(gpu_ids, str):
            parts = [p.strip() for p in gpu_ids.split(",") if p.strip()]
        else:
            parts = list(gpu_ids)
        resolved = []
        invalid = []
        for item in parts:
            try:
                idx = int(item)
            except (TypeError, ValueError):
                invalid.append(item)
                continue
            if 0 <= idx < visible_count and idx not in resolved:
                resolved.append(idx)
            elif idx < 0 or idx >= visible_count:
                invalid.append(idx)
        if invalid or not resolved:
            raise ValueError(
                f"Invalid WARP_GPU_IDS={gpu_ids!r}; visible range is 0..{visible_count - 1}"
            )

    return [torch.device(f"cuda:{idx}") for idx in resolved]

def _mair_cfg_value(runtime_config, config_name, default):
    # 运行语义只由不可变任务快照决定；环境变量不再暗中改变同一份配置的结果。
    configured = runtime_config.get(config_name)
    if configured is not None:
        return configured
    return default

def _mair_cfg_int(runtime_config, config_name, default, min_value=None, max_value=None):
    try:
        value = int(_mair_cfg_value(runtime_config, config_name, default))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{config_name} must be an integer") from exc
    if min_value is not None and value < int(min_value):
        raise ValueError(f"{config_name} must be >= {int(min_value)}")
    if max_value is not None and value > int(max_value):
        raise ValueError(f"{config_name} must be <= {int(max_value)}")
    return value

def _mair_cfg_bool(runtime_config, config_name, default):
    """从任务快照读取布尔型运行参数。"""
    value = _mair_cfg_value(runtime_config, config_name, default)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "on", "yes", "enable", "enabled"}:
            return True
        if normalized in {"0", "false", "off", "no", "disable", "disabled"}:
            return False
        raise ValueError(f"{config_name} must be a boolean")
    return bool(value)

def _next_buffer_capacity(required):
    """按 2 的幂增长缓冲区，避免相邻 block 尺寸变化时频繁重新分配。"""
    required = max(1, int(required))
    return 1 << (required - 1).bit_length()

class _WarpGpuSlot:
    """单个 GPU warp 资源槽。

    槽被一个 block 独占，内部 host/device storage 因而可以安全复用。所有 storage
    使用一维连续内存，再按当前 block 的精确形状 view，避免较大缓存切片产生非连续
    stride，确保 GDAL ``buf_obj`` 和异步 H2D/D2H 都能直接使用。
    """

    def __init__(self, device, stream, pin_memory=True, reuse_device_buffers=True):
        self.device = torch.device(device)
        self.stream = stream
        self.pin_memory = bool(pin_memory)
        self.reuse_device_buffers = bool(reuse_device_buffers)

        self.host_source_storage = None
        self.host_grid_storage = None
        self.host_output_storage = None
        self.host_validity_storage = None
        self.device_input_storage = None
        self.device_source_storage = None
        self.device_grid_storage = None
        self.device_output_storage = None
        self.device_transfer_storage = None
        self.device_validity_storage = None
        # aten 的 out 变体并非所有 PyTorch 后端都实现；首次失败后固定回退公开 API。
        self.grid_sample_out_support = {}

    @staticmethod
    def _ensure_host_storage(storage, required, pin_memory, dtype):
        if (
            storage is None
            or storage.numel() < required
            or storage.dtype != dtype
        ):
            storage = torch.empty(
                _next_buffer_capacity(required),
                dtype=dtype,
                device="cpu",
                pin_memory=bool(pin_memory),
            )
        return storage

    def _ensure_device_storage(self, storage, required, dtype):
        if (
            storage is None
            or storage.numel() < required
            or storage.dtype != dtype
        ):
            storage = torch.empty(
                _next_buffer_capacity(required),
                dtype=dtype,
                device=self.device,
            )
        return storage

    def host_source_view(self, bands, height, width, dtype=torch.float32):
        required = int(bands) * int(height) * int(width)
        self.host_source_storage = self._ensure_host_storage(
            self.host_source_storage, required, self.pin_memory, dtype
        )
        return self.host_source_storage[:required].view(1, bands, height, width)

    def host_grid_view(self, height, width, dtype=torch.float32):
        required = int(height) * int(width) * 2
        self.host_grid_storage = self._ensure_host_storage(
            self.host_grid_storage, required, self.pin_memory, dtype
        )
        return self.host_grid_storage[:required].view(1, height, width, 2)

    def host_output_view(self, bands, height, width, dtype=torch.float32):
        required = int(bands) * int(height) * int(width)
        self.host_output_storage = self._ensure_host_storage(
            self.host_output_storage, required, self.pin_memory, dtype
        )
        return self.host_output_storage[:required].view(1, bands, height, width)

    def host_validity_view(self, bands, height, width, dtype=torch.float32):
        required = int(bands) * int(height) * int(width)
        self.host_validity_storage = self._ensure_host_storage(
            self.host_validity_storage, required, self.pin_memory, dtype
        )
        return self.host_validity_storage[:required].view(1, bands, height, width)

    def device_source_view(self, bands, height, width, dtype=torch.float32):
        required = int(bands) * int(height) * int(width)
        self.device_source_storage = self._ensure_device_storage(
            self.device_source_storage, required, dtype
        )
        return self.device_source_storage[:required].view(1, bands, height, width)

    def device_input_view(self, bands, height, width, dtype):
        required = int(bands) * int(height) * int(width)
        self.device_input_storage = self._ensure_device_storage(
            self.device_input_storage, required, dtype
        )
        return self.device_input_storage[:required].view(1, bands, height, width)

    def device_grid_view(self, height, width, dtype=torch.float32):
        required = int(height) * int(width) * 2
        self.device_grid_storage = self._ensure_device_storage(
            self.device_grid_storage, required, dtype
        )
        return self.device_grid_storage[:required].view(1, height, width, 2)

    def device_output_view(self, bands, height, width, dtype=torch.float32):
        required = int(bands) * int(height) * int(width)
        self.device_output_storage = self._ensure_device_storage(
            self.device_output_storage, required, dtype
        )
        return self.device_output_storage[:required].view(1, bands, height, width)

    def device_transfer_view(self, bands, height, width, dtype):
        required = int(bands) * int(height) * int(width)
        self.device_transfer_storage = self._ensure_device_storage(
            self.device_transfer_storage, required, dtype
        )
        return self.device_transfer_storage[:required].view(
            1, bands, height, width
        )

    def device_validity_view(self, bands, height, width, dtype=torch.float32):
        required = int(bands) * int(height) * int(width)
        self.device_validity_storage = self._ensure_device_storage(
            self.device_validity_storage, required, dtype
        )
        return self.device_validity_storage[:required].view(1, bands, height, width)

    def synchronize(self):
        self.stream.synchronize()

class _WarpGpuResourcePool:
    """每张 GPU 的有界资源槽池；归还槽前始终同步其 stream。"""

    def __init__(self, device, slot_count, stream_count, pin_memory, reuse_device_buffers):
        self.device = torch.device(device)
        slot_count = max(1, int(slot_count))
        stream_count = max(1, int(stream_count))
        self._available = queue.LifoQueue(maxsize=slot_count)
        self._slot_count = slot_count
        self._closed = False

        streams = []
        created_slots = []
        try:
            with torch.cuda.device(self.device):
                streams = [
                    torch.cuda.Stream(device=self.device)
                    for _ in range(stream_count)
                ]
            for slot_index in range(slot_count):
                slot = _WarpGpuSlot(
                    self.device,
                    streams[slot_index % stream_count],
                    pin_memory=pin_memory,
                    reuse_device_buffers=reuse_device_buffers,
                )
                created_slots.append(slot)
                self._available.put(slot)
        except Exception as exc:
            for stream in streams:
                try:
                    stream.synchronize()
                except Exception:
                    pass
            for slot in created_slots:
                self._clear_slot(slot)
            self._available = None
            self._closed = True
            raise RuntimeError(
                f"Failed to initialize Warp GPU resource pool on {self.device}"
            ) from exc

    @staticmethod
    def _clear_slot(slot):
        slot.host_source_storage = None
        slot.host_grid_storage = None
        slot.host_output_storage = None
        slot.host_validity_storage = None
        slot.device_input_storage = None
        slot.device_source_storage = None
        slot.device_grid_storage = None
        slot.device_output_storage = None
        slot.device_transfer_storage = None
        slot.device_validity_storage = None
        slot.grid_sample_out_support.clear()
        slot.stream = None

    def acquire(self):
        return self._available.get()

    def acquire_nowait(self):
        return self._available.get_nowait()

    def release(self, slot):
        # 即使 block 异常退出，也不能让后续任务覆盖尚未完成异步操作的 storage。
        try:
            slot.synchronize()
        finally:
            self._available.put(slot)

    def release_completed(self, slot):
        """归还已经显式同步完成的槽，避免正常路径重复 synchronize。"""
        self._available.put(slot)

    def close(self):
        """同步并释放本 Warper 自己持有的 stream 与全部复用 buffer。"""
        if self._closed:
            return
        slots = []
        for _ in range(self._slot_count):
            try:
                slots.append(self._available.get_nowait())
            except queue.Empty as exc:
                for slot in slots:
                    self._available.put(slot)
                raise RuntimeError(
                    "Warp GPU resource pool closed while a slot is still in use"
                ) from exc
        errors = []
        for slot in slots:
            try:
                slot.synchronize()
            except Exception as exc:
                errors.append(exc)
            self._clear_slot(slot)
        self._closed = True
        self._available = None
        if errors:
            raise RuntimeError(
                f"Warp GPU stream synchronization failed on {self.device}"
            ) from errors[0]

class _WarpGpuSlotBroker:
    """Keep the stable GPU affinity but escape a contended device promptly."""

    def __init__(self, pools):
        self._pools = tuple(pools)
        self._closed = False
        self._condition = threading.Condition()

    def acquire(self, preferred_index=None, steal_after_seconds=0.001):
        preferred_index = (
            None if preferred_index is None else int(preferred_index)
        )
        steal_after_seconds = max(0.0, float(steal_after_seconds))
        pool_count = len(self._pools)
        if pool_count <= 0:
            raise RuntimeError("Warp GPU slot broker has no resource pools")
        preferred_valid = (
            preferred_index is not None
            and 0 <= preferred_index < pool_count
        )
        first = preferred_index if preferred_valid else 0
        preferred_pool = self._pools[first]
        try:
            return preferred_pool, preferred_pool.acquire_nowait()
        except queue.Empty:
            pass
        steal_deadline = time.perf_counter() + steal_after_seconds
        with self._condition:
            while True:
                if self._closed:
                    raise RuntimeError("Warp GPU slot broker is closed")

                # For the first millisecond preserve the old task-to-GPU
                # affinity.  After that, a free slot on any GPU may take the
                # block so a contended card cannot fill the whole inflight set.
                if preferred_valid and time.perf_counter() < steal_deadline:
                    candidate_pools = (preferred_pool,)
                else:
                    candidate_pools = tuple(
                        self._pools[(first + offset) % pool_count]
                        for offset in range(pool_count)
                    )
                for pool in candidate_pools:
                    try:
                        return pool, pool.acquire_nowait()
                    except queue.Empty:
                        continue

                remaining = steal_deadline - time.perf_counter()
                self._condition.wait(
                    timeout=(
                        min(steal_after_seconds, remaining)
                        if remaining > 0.0
                        else steal_after_seconds
                    )
                )

    def release(self, pool, slot, *, completed):
        if completed:
            pool.release_completed(slot)
        else:
            pool.release(slot)
        with self._condition:
            self._condition.notify()

    def close(self):
        with self._condition:
            self._closed = True
            self._condition.notify_all()

def _mair_realistic_grid_sample_warmup(warp_devices, block_size, src_bands):
    if not warp_devices:
        return
    # Keep this close to the real TRI block path without excessive memory cost.
    warm_size = int(max(256, min(int(block_size), 1024)))
    warm_bands = int(max(1, min(int(src_bands), 3)))
    warmed = 0
    for device in warp_devices:
        try:
            with torch.cuda.device(device), torch.inference_mode():
                src = torch.zeros((1, warm_bands, warm_size, warm_size), dtype=torch.float32, device=device)
                yy, xx = torch.meshgrid(
                    torch.linspace(-1.0, 1.0, warm_size, device=device),
                    torch.linspace(-1.0, 1.0, warm_size, device=device),
                    indexing="ij",
                )
                grid = torch.stack((xx, yy), dim=-1).unsqueeze(0)
                out = F.grid_sample(src, grid, mode='bilinear', padding_mode='zeros', align_corners=True)
                # Also touch host transfer path used by warped_tensor.cpu().numpy().
                _ = out[:, :, :1, :1].detach().cpu().numpy()
                torch.cuda.synchronize(device)
                del src, yy, xx, grid, out
            warmed += 1
        except Exception as exc:
            print(f"[Warper-GPU Warning] Warmup skipped on {device}: {exc}")
    if warmed:
        print(f"[Warper-GPU] Realistic grid_sample warmup finished on {warmed} CUDA/ROCm device(s).")

def _capture_warp_cuda_baseline(warp_devices):
    """记录 Warper 创建 stream/buffer 前的 allocated/reserved 显存基线。"""
    baseline = {}
    for device in warp_devices:
        device_index = int(torch.device(device).index)
        with torch.cuda.device(device_index):
            torch.cuda.synchronize()
            baseline[device_index] = (
                int(torch.cuda.memory_allocated(device_index)),
                int(torch.cuda.memory_reserved(device_index)),
            )
    return baseline

def _release_warp_cuda_allocator(warp_devices, baseline_memory):
    """释放 Warper allocator，并验证 allocated/reserved 都回落到基线。"""
    if not warp_devices:
        return
    gc.collect()
    leaks = []
    stats = []
    for device in warp_devices:
        device_index = int(torch.device(device).index)
        with torch.cuda.device(device_index):
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            allocated = int(torch.cuda.memory_allocated(device_index))
            reserved = int(torch.cuda.memory_reserved(device_index))
            baseline_allocated, baseline_reserved = baseline_memory.get(
                device_index, (0, 0)
            )
            baseline_allocated = int(baseline_allocated)
            baseline_reserved = int(baseline_reserved)
            stats.append(
                f"cuda:{device_index} allocated={allocated} reserved={reserved} "
                f"(baseline={baseline_allocated}/{baseline_reserved})"
            )
            if (
                allocated
                > baseline_allocated + _CUDA_BASELINE_TOLERANCE_BYTES
                or reserved
                > baseline_reserved + _CUDA_BASELINE_TOLERANCE_BYTES
            ):
                leaks.append(
                    (
                        device_index,
                        baseline_allocated,
                        baseline_reserved,
                        allocated,
                        reserved,
                    )
                )
    print("[Warper-GPU] Allocator released: " + ", ".join(stats))
    if leaks:
        detail = ", ".join(
            f"cuda:{device_index} baseline_allocated={baseline_allocated} "
            f"baseline_reserved={baseline_reserved} allocated={allocated} "
            f"reserved={reserved}"
            for (
                device_index,
                baseline_allocated,
                baseline_reserved,
                allocated,
                reserved,
            ) in leaks
        )
        raise RuntimeError(
            "Warper GPU allocated/reserved memory did not return to "
            "baseline+64MiB: " + detail
        )
