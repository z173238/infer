"""Warp 高层流水线编排入口。"""

import os
import time
from pathlib import Path
import numpy as np
from .extended_bundle import (
    _build_extended_tri_bundle,
    _cleanup_stale_bundle_partials,
    _recover_extended_bundle,
    _remove_published_extended_bundle,
)
from .gdal_runtime import (
    _temporary_gdal_exceptions,
    _temporary_gdal_options,
)
from .gdal_warp import warp_with_geocoords
from .publication import (
    _cleanup_raster_family,
    _cleanup_stale_raster_partials,
    _exclusive_raster_output_lock,
    _fsync_directory,
    _fsync_file,
    _promote_raster_output,
    _raster_family_members,
    _recover_raster_transaction,
    _temporary_raster_path,
    _validate_completed_raster,
)

def main_warp_process(matches_file, img_src_path, img_ref, output_path, target_points,
                      ref_gt=None, ref_proj=None, adaptive_sampling=True, warp_method='TPS',
                      runtime_config=None, runtime_device=None):
    total_started = time.perf_counter()
    if runtime_config is None:
        raise ValueError("main_warp_process requires an explicit RuntimeConfig")
    if not os.path.exists(matches_file):
        raise FileNotFoundError(f"Matches file not found: {matches_file}")
    gdal_cache_mb = int(runtime_config.get("WARP_GDAL_CACHE_MB", 2048))
    if gdal_cache_mb <= 0:
        raise ValueError("WARP_GDAL_CACHE_MB must be a positive integer")
    print(f"\n[Warper Module] Loading matches from: {matches_file}")
    print(
        f"[Warper Runtime] GDAL cache={gdal_cache_mb} MiB; "
        f"GTiff compression threads="
        f"{int(runtime_config.get('WARP_GTIFF_THREADS', min(16, max(1, os.cpu_count() or 8))))}"
    )
    with np.load(matches_file) as data:
        missing = {"pts_ref", "pts_src"} - set(data.files)
        if missing:
            raise ValueError(
                f"Matches file uses an unsupported schema; missing {sorted(missing)}"
            )
        pts_ref = np.asarray(data["pts_ref"])
        pts_src = np.asarray(data["pts_src"])
    final_path = Path(output_path)
    final_path.parent.mkdir(parents=True, exist_ok=True)
    with _exclusive_raster_output_lock(final_path):
        _recover_raster_transaction(final_path)
        _cleanup_stale_raster_partials(final_path)
        _recover_extended_bundle(final_path)
        _cleanup_stale_bundle_partials(final_path)
        temp_path = _temporary_raster_path(final_path)
        _cleanup_raster_family(temp_path)
        try:
            warp_started = time.perf_counter()
            with _temporary_gdal_exceptions(), _temporary_gdal_options(
                {
                    "GDAL_NUM_THREADS": "ALL_CPUS",
                    "GDAL_CACHEMAX": str(gdal_cache_mb),
                    "GDAL_TIFF_INTERNAL_MASK": "YES",
                    "GDAL_PAM_ENABLED": "NO",
                },
                process_wide=True,
            ):
                expected_spec = warp_with_geocoords(
                    src_path=img_src_path,
                    img_ref=img_ref,
                    matches_src=pts_src,
                    matches_ref=pts_ref,
                    output_path=str(temp_path),
                    tp_count=target_points,
                    ref_gt=ref_gt,
                    ref_proj=ref_proj,
                    is_adaptive=adaptive_sampling,
                    warp_method=warp_method,
                    runtime_config=runtime_config,
                    runtime_device=runtime_device,
                )
            warp_elapsed = time.perf_counter() - warp_started
            flush_started = time.perf_counter()
            temp_family = _raster_family_members(temp_path)
            if temp_path not in temp_family:
                raise RuntimeError(
                    f"Warp did not produce the required temporary raster: {temp_path}"
                )
            for member in temp_family:
                _fsync_file(member)
            _fsync_directory(temp_path.parent)
            flush_elapsed = time.perf_counter() - flush_started
            verify_started = time.perf_counter()
            _validate_completed_raster(temp_path, expected_spec)
            verify_elapsed = time.perf_counter() - verify_started
            publish_started = time.perf_counter()
            _promote_raster_output(temp_path, final_path, expected_spec)
            publish_elapsed = time.perf_counter() - publish_started
            print(f"[Warper] Raster output atomically published: {final_path}")
            print(
                "[Warper Timing] "
                f"warp={warp_elapsed:.3f}s, flush_fsync={flush_elapsed:.3f}s, "
                f"verify={verify_elapsed:.3f}s, publish={publish_elapsed:.3f}s, "
                f"total={time.perf_counter() - total_started:.3f}s"
            )
            bundle_requested = bool(
                runtime_config.get("WARP_EXTENDED_BUNDLE", False)
            )
            bundle_required = bool(
                str(warp_method).strip().upper() == "TRI"
                and expected_spec.bounds_contract is not None
                and expected_spec.bounds_contract[
                    "exact_mesh_exceeds_canonical"
                ]
            )
            if bundle_requested and bundle_required:
                bundle_started = time.perf_counter()
                try:
                    with _temporary_gdal_exceptions(), _temporary_gdal_options(
                        {
                            "GDAL_NUM_THREADS": "ALL_CPUS",
                            "GDAL_CACHEMAX": str(gdal_cache_mb),
                            "GDAL_TIFF_INTERNAL_MASK": "YES",
                            "GDAL_PAM_ENABLED": "NO",
                        },
                        process_wide=True,
                    ):
                        _build_extended_tri_bundle(
                            final_path,
                            expected_spec,
                            src_path=img_src_path,
                            img_ref=img_ref,
                            matches_src=pts_src,
                            matches_ref=pts_ref,
                            target_points=target_points,
                            ref_gt=ref_gt,
                            ref_proj=ref_proj,
                            adaptive_sampling=adaptive_sampling,
                            runtime_config=runtime_config,
                            runtime_device=runtime_device,
                        )
                except Exception:
                    # _build_extended_tri_bundle publishes through a directory
                    # transaction.  A failed candidate must not delete the
                    # previously verified bundle that the transaction preserved.
                    raise
                print(
                    "[Warper Bundle Timing] "
                    f"total={time.perf_counter() - bundle_started:.3f}s"
                )
            else:
                _remove_published_extended_bundle(final_path)
        except Exception:
            _cleanup_raster_family(temp_path)
            raise
