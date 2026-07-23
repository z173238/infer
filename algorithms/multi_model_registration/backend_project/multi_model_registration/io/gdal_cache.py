import threading

import numpy as np
from osgeo import gdal

def _cfg(runtime_config, name, default):
    """只从显式任务配置读取性能参数，避免同进程任务继承根配置。"""
    if runtime_config is None:
        return default
    getter = getattr(runtime_config, "get", None)
    return getter(name, default) if getter is not None else default


# GDAL block cache is a process-global state.  The fast RAM loader may tune it
# temporarily, but it must not leak that setting into later stages such as TRI
# warping, where random source-window reads are very sensitive to cache size.
_GDAL_CACHE_SCOPE_LOCK = threading.RLock()


def _format_cache_gb(cache_bytes):
    try:
        return f"{float(cache_bytes) / (1024 ** 3):.2f} GB"
    except Exception:
        return "unknown"


def _begin_gdal_cache_scope_for_ram_load(w, h, dtype_np, runtime_config=None):
    """
    Temporarily tune GDAL's process-global block cache for RAM preloading.

    Why this exists:
        gdal.SetCacheMax() is process-global.  If the RAM loader leaves a small
        cache limit behind, the later warper can become much slower because its
        block/strip reads start thrashing.  Therefore this function returns a
        scope object that must be restored in a finally block.

    Default behavior:
        - If IO_RAM_GDAL_CACHE_GB <= 0: do not change GDAL cache at all.
        - Otherwise: set a temporary cache limit for this RAM load only.
        - IO_RESTORE_GDAL_CACHE_AFTER_RAM_LOAD defaults to True.
    """
    cache_gb = float(_cfg(runtime_config, "IO_RAM_GDAL_CACHE_GB", 8.0))
    if cache_gb <= 0:
        return {
            "active": False,
            "restore": False,
            "old_cache_max": None,
            "new_cache_max": None,
            "lock_acquired": False,
        }

    scope = {
        "active": False,
        "restore": bool(
            _cfg(runtime_config, "IO_RESTORE_GDAL_CACHE_AFTER_RAM_LOAD", True)
        ),
        "old_cache_max": None,
        "new_cache_max": None,
        "lock_acquired": False,
    }

    try:
        _GDAL_CACHE_SCOPE_LOCK.acquire()
        scope["lock_acquired"] = True

        old_cache_max = int(gdal.GetCacheMax())
        scope["old_cache_max"] = old_cache_max

        # 避免把 cache 开得比输出数组还大，默认最多按 IO_RAM_GDAL_CACHE_GB 控制。
        out_bytes = int(w) * int(h) * np.dtype(dtype_np).itemsize
        cache_bytes = int(min(cache_gb * (1024 ** 3), max(out_bytes // 8, 512 * 1024 ** 2)))
        cache_bytes = max(64 * 1024 ** 2, cache_bytes)

        gdal.SetCacheMax(cache_bytes)
        scope["active"] = True
        scope["new_cache_max"] = cache_bytes
        print(
            f"[IO] GDAL block cache temporarily set to {_format_cache_gb(cache_bytes)} "
        )

    except Exception as e:
        print(f"[IO Warning] Failed to set temporary GDAL cache: {e}")
        if scope.get("lock_acquired", False):
            try:
                _GDAL_CACHE_SCOPE_LOCK.release()
            except Exception:
                pass
            scope["lock_acquired"] = False

    return scope


def _end_gdal_cache_scope_for_ram_load(scope, runtime_config=None):
    """Restore GDAL block cache after RAM loading so the warper is not affected."""
    if not isinstance(scope, dict) or not scope.get("lock_acquired", False):
        return

    try:
        old_cache_max = scope.get("old_cache_max", None)
        restore = bool(scope.get("restore", True))

        if restore and old_cache_max is not None:
            # Optional eviction pass.  This removes RAM-loader-era blocks before
            # restoring the previous limit, preventing later warp reads from
            # inheriting a cache filled by the preload stage.
            flush_mb = float(
                _cfg(runtime_config, "IO_RAM_GDAL_CACHE_FLUSH_MB", 64.0)
            )
            if flush_mb > 0:
                flush_bytes = max(1, int(flush_mb * 1024 * 1024))
                try:
                    gdal.SetCacheMax(flush_bytes)
                except Exception:
                    pass

            gdal.SetCacheMax(int(old_cache_max))
            print(f"[IO] GDAL block cache restored to {_format_cache_gb(old_cache_max)} after RAM load.")
        else:
            print("[IO] GDAL block cache restoration disabled by IO_RESTORE_GDAL_CACHE_AFTER_RAM_LOAD=False.")

    except Exception as e:
        print(f"[IO Warning] Failed to restore GDAL cache after RAM load: {e}")
    finally:
        try:
            _GDAL_CACHE_SCOPE_LOCK.release()
        except Exception:
            pass
