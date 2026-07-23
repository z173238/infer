import concurrent.futures
import queue
import threading
from dataclasses import dataclass

import numpy as np
from osgeo import gdal
from tqdm import tqdm

from multi_model_registration.io.gdal_cache import _begin_gdal_cache_scope_for_ram_load, _cfg, _end_gdal_cache_scope_for_ram_load


@dataclass(frozen=True)
class _StripeResult:
    stripe_id: int
    status: str
    exception: object = None


def _set_gdal_cache_for_ram_load(w, h, dtype_np, runtime_config=None):
    """
    Backward-compatible wrapper.

    Older code used this helper as a one-way setter.  It now returns a scope
    object; callers should pass it to _end_gdal_cache_scope_for_ram_load() in a
    finally block.  Keeping the name minimizes the patch surface.
    """
    return _begin_gdal_cache_scope_for_ram_load(w, h, dtype_np, runtime_config)


def _compute_stripes(width, height, dtype_np, band_block_y=1, runtime_config=None):
    """
    使用 full-width stripe，保证 raw_image[y:y+bh, :] 是连续内存，
    允许 GDAL RasterIO 直接写入预分配 numpy buffer，避免 chunk 临时数组和二次 copy。
    """
    target_mb = float(_cfg(runtime_config, "IO_RAM_STRIPE_TARGET_MB", 512.0))
    target_bytes = max(16 * 1024 * 1024, int(target_mb * 1024 * 1024))
    row_bytes = max(1, int(width) * np.dtype(dtype_np).itemsize)
    stripe_h = max(1, target_bytes // row_bytes)

    # 尽量对齐 GDAL block 高度，减少重复解压 strip/tile。
    if band_block_y and band_block_y > 1:
        stripe_h = max(band_block_y, (stripe_h // band_block_y) * band_block_y)
    stripe_h = max(1, min(int(stripe_h), int(height)))

    return [(0, y, int(width), min(stripe_h, int(height) - y)) for y in range(0, int(height), stripe_h)]


def _read_full_resolution_stripe_direct(
    path, raw_image, out_gdal_type, num_threads, desc, runtime_config=None
):
    """
    新版默认 RAM 读取器。

    原旧逻辑：
        11446 个 3072x3072 小块 -> 每块 gdal.Open -> ReadAsArray -> 返回 chunk -> 主线程写入 raw_image

    新逻辑：
        数百个 full-width stripe -> 每个 worker 复用一个 GDAL Dataset -> ReadAsArray(buf_obj=raw_image view)

    精度：
        不重采样、不跳过、不改变 band、不改 nodata、不改像素值。
        只是减少 Python 调度、dataset 反复打开和临时数组 copy。
    """
    h, w = raw_image.shape[:2]
    dtype_np = raw_image.dtype

    ds_info = gdal.Open(path, gdal.GA_ReadOnly)
    if ds_info is None:
        raise RuntimeError(f"Could not open {path}")
    block_x, block_y = ds_info.GetRasterBand(1).GetBlockSize()
    ds_info = None

    stripes = _compute_stripes(
        w, h, dtype_np, band_block_y=block_y, runtime_config=runtime_config
    )
    workers = int(_cfg(runtime_config, "IO_RAM_READ_WORKERS", num_threads))
    workers = max(1, min(workers, len(stripes)))

    cache_scope = _set_gdal_cache_for_ram_load(w, h, dtype_np, runtime_config)
    print(
        f"[IO] Fast RAM loader: STRIPE_DIRECT | stripes={len(stripes)} | "
        f"workers={workers} | stripe≈{stripes[0][3]} rows | block={block_x}x{block_y}"
    )

    # GDAL_NUM_THREADS 是进程内 config，不是系统 export。
    # 对全量多线程外部分片读取，默认避免内部再 ALL_CPUS 造成过度竞争。
    old_gdal_threads = gdal.GetConfigOption("GDAL_NUM_THREADS")
    internal_threads = str(_cfg(runtime_config, "IO_GDAL_INTERNAL_THREADS", "1"))
    try:
        gdal.SetConfigOption("GDAL_NUM_THREADS", internal_threads)
    except Exception:
        pass

    task_q = queue.Queue(maxsize=max(2, workers * 2))
    result_q = queue.Queue()
    cancel_event = threading.Event()
    first_error = []
    error_lock = threading.Lock()

    def _report_fatal(stripe_id, exc):
        with error_lock:
            if not first_error:
                first_error.append(exc)
        cancel_event.set()
        result_q.put(_StripeResult(stripe_id, "error", exc))

    def _worker_loop(worker_id):
        ds = None
        try:
            ds = gdal.Open(path, gdal.GA_ReadOnly)
            if ds is None:
                raise RuntimeError(f"worker {worker_id}: could not open dataset")
            band = ds.GetRasterBand(1)

            while not cancel_event.is_set():
                try:
                    item = task_q.get(timeout=0.1)
                except queue.Empty:
                    continue
                if item is None:
                    task_q.task_done()
                    break

                stripe_id, stripe = item
                _, y, bw, bh = stripe
                try:
                    out_view = raw_image[y:y + bh, :]
                    # full-width stripe view 必须连续；否则 buf_obj 可能无效。
                    if not out_view.flags["C_CONTIGUOUS"]:
                        raise RuntimeError("internal stripe view is not C-contiguous")

                    arr = band.ReadAsArray(
                        0, y, bw, bh,
                        buf_xsize=bw,
                        buf_ysize=bh,
                        buf_type=out_gdal_type,
                        buf_obj=out_view
                    )

                    if arr is None:
                        raise RuntimeError(
                            f"ReadAsArray returned None for stripe y={y}, h={bh}"
                        )
                    # 某些 GDAL Python 版本即使传入 buf_obj 也会返回新数组。
                    # 这种情况下显式写回，保持兼容。
                    if arr is not out_view:
                        out_view[:, :] = arr

                except TypeError:
                    # 兼容旧 GDAL Python：不支持 buf_obj 时回退到该 stripe 内的旧读法。
                    arr = band.ReadAsArray(0, y, bw, bh)
                    if arr is None:
                        raise RuntimeError(
                            f"legacy ReadAsArray returned None for stripe y={y}, h={bh}"
                        )
                    raw_image[y:y + bh, :] = arr
                except Exception as e:
                    _report_fatal(stripe_id, e)
                else:
                    result_q.put(_StripeResult(stripe_id, "ok"))
                finally:
                    task_q.task_done()

        except Exception as e:
            _report_fatal(-1, e)
        finally:
            ds = None

    threads = []
    for tid in range(workers):
        t = threading.Thread(target=_worker_loop, args=(tid,), daemon=True)
        t.start()
        threads.append(t)

    completed = 0
    submitted = 0
    try:
        with tqdm(total=len(stripes), desc=f"[IO] Loading {desc}", unit="stripe") as pbar:
            while completed < len(stripes) and not cancel_event.is_set():
                # 生产与消费交错进行；有界队列满时定期检查 worker 致命错误。
                while submitted < len(stripes) and not cancel_event.is_set():
                    try:
                        task_q.put((submitted, stripes[submitted]), timeout=0.05)
                        submitted += 1
                    except queue.Full:
                        break

                try:
                    result = result_q.get(timeout=0.1)
                except queue.Empty:
                    if not any(thread.is_alive() for thread in threads):
                        _report_fatal(
                            -1,
                            RuntimeError(
                                "all stripe workers exited before the load completed"
                            ),
                        )
                    continue

                if result.status == "error":
                    break
                completed += 1
                pbar.update(1)

        if first_error:
            raise RuntimeError(f"stripe direct load failed: {first_error[0]}") from first_error[0]
        if completed != len(stripes):
            raise RuntimeError(
                f"stripe direct completion mismatch: {completed}/{len(stripes)}"
            )

        for _ in threads:
            task_q.put(None)
        for thread in threads:
            thread.join()

    finally:
        cancel_event.set()
        for thread in threads:
            thread.join(timeout=1.0)
        try:
            gdal.SetConfigOption("GDAL_NUM_THREADS", old_gdal_threads)
        except Exception:
            pass
        _end_gdal_cache_scope_for_ram_load(cache_scope, runtime_config)


def _read_full_resolution_block_legacy(
    path, raw_image, num_threads, desc, runtime_config=None
):
    """旧版分块读取逻辑，作为保守 fallback。"""
    h, w = raw_image.shape[:2]
    block_size = int(_cfg(runtime_config, "IO_RAM_LEGACY_BLOCK_SIZE", 3072))
    blocks = []
    for y in range(0, h, block_size):
        for x in range(0, w, block_size):
            bw = min(block_size, w - x)
            bh = min(block_size, h - y)
            blocks.append((x, y, bw, bh))

    def _worker(args):
        bx, by, bw, bh = args
        ds = gdal.Open(path)
        if ds is None:
            raise RuntimeError(f"legacy worker could not open dataset: {path}")
        data = ds.GetRasterBand(1).ReadAsArray(bx, by, bw, bh)
        ds = None
        if data is None:
            raise RuntimeError(
                "legacy block read returned no data: "
                f"x={bx}, y={by}, w={bw}, h={bh}"
            )
        return bx, by, bw, bh, data

    print(f"[IO] Fallback RAM loader: BLOCK_LEGACY | blocks={len(blocks)} | workers={num_threads}")
    with concurrent.futures.ThreadPoolExecutor(max_workers=num_threads) as executor:
        future_to_block = {executor.submit(_worker, b): b for b in blocks}
        with tqdm(total=len(blocks), desc=f"[IO] Loading {desc}", unit="blk") as pbar:
            for future in concurrent.futures.as_completed(future_to_block):
                bx, by, bw, bh, chunk = future.result()
                raw_image[by:by + bh, bx:bx + bw] = chunk
                pbar.update(1)


def _read_full_resolution_to_ram(
    path, raw_image, out_gdal_type, num_threads, desc, runtime_config=None
):
    """选择 RAM loader backend；auto 与 stripe_direct 均不掩盖真实 I/O 故障。"""
    backend = str(_cfg(runtime_config, "IO_RAM_LOAD_BACKEND", "auto")).strip().lower()
    if backend == "block_legacy":
        return _read_full_resolution_block_legacy(
            path, raw_image, num_threads, desc, runtime_config
        )

    if backend in ("auto", "stripe_direct"):
        return _read_full_resolution_stripe_direct(
            path, raw_image, out_gdal_type, num_threads, desc, runtime_config
        )

    raise ValueError(
        "IO_RAM_LOAD_BACKEND must be auto/stripe_direct/block_legacy; "
        f"got {backend!r}"
    )
