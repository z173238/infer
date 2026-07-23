# -*- coding: utf-8 -*-
from __future__ import annotations

import functools
import os
import sys
import threading
from pathlib import Path


# GDAL error handlers are not reliably inherited by Python ThreadPool worker
# threads. In DISK-mode pre-check/evaluation, gdal.Warp()/Translate() may be
# called inside worker threads, so the handler must be installed around each
# GDAL call in the current thread.
_GDAL_WRAP_LOCK = threading.Lock()
_GDAL_WRAPPERS_INSTALLED = False
_ORIGINAL_GDAL_WARP = None
_ORIGINAL_GDAL_TRANSLATE = None
_GDAL_ENV_CONFIGURED = False

_SUPPRESSED_GDAL_MESSAGES = (
    "PIXELTYPE=SIGNEDBYTE",
    "Value 0 in the source dataset has been changed to 1 in the destination dataset",
)


def _valid_proj_dir(path: str | os.PathLike | None) -> bool:
    if not path:
        return False
    return (Path(path) / "proj.db").is_file()


def _valid_gdal_data_dir(path: str | os.PathLike | None) -> bool:
    if not path:
        return False
    p = Path(path)
    if not p.is_dir():
        return False
    # GDAL data layouts differ between versions. These files cover common Conda/OSGeo layouts.
    markers = (
        "pcs.csv",
        "gcs.csv",
        "coordinate_axis.csv",
        "gt_datum.csv",
        "gdalvrt.xsd",
    )
    return any((p / m).exists() for m in markers) or any(p.iterdir())


def _candidate_prefixes() -> list[Path]:
    prefixes: list[Path] = []

    for value in (
        os.environ.get("CONDA_PREFIX"),
        sys.prefix,
        sys.base_prefix,
    ):
        if value:
            p = Path(value)
            if p not in prefixes:
                prefixes.append(p)

    # Windows Conda packages often keep GDAL/PROJ data below Library/share.
    # Also check current executable parents for embedded/portable installs.
    try:
        exe = Path(sys.executable).resolve()
        for p in (exe.parent, exe.parent.parent, exe.parent.parent.parent):
            if p not in prefixes:
                prefixes.append(p)
    except Exception:
        pass

    return prefixes


def _find_proj_dir() -> Path | None:
    env_path = os.environ.get("PROJ_LIB") or os.environ.get("PROJ_DATA")
    if _valid_proj_dir(env_path):
        return Path(env_path)

    candidates: list[Path] = []
    for prefix in _candidate_prefixes():
        candidates.extend([
            prefix / "share" / "proj",
            prefix / "Library" / "share" / "proj",
            prefix / "Library" / "proj",
        ])

    candidates.extend([
        Path("/usr/share/proj"),
        Path("/usr/local/share/proj"),
        Path("/opt/homebrew/share/proj"),
    ])

    for path in candidates:
        if _valid_proj_dir(path):
            return path
    return None


def _find_gdal_data_dir() -> Path | None:
    env_path = os.environ.get("GDAL_DATA")
    if _valid_gdal_data_dir(env_path):
        return Path(env_path)

    candidates: list[Path] = []
    for prefix in _candidate_prefixes():
        candidates.extend([
            prefix / "share" / "gdal",
            prefix / "Library" / "share" / "gdal",
            prefix / "Library" / "gdal",
        ])

    candidates.extend([
        Path("/usr/share/gdal"),
        Path("/usr/local/share/gdal"),
        Path("/opt/homebrew/share/gdal"),
    ])

    for path in candidates:
        if _valid_gdal_data_dir(path):
            return path
    return None


def setup_gdal_environment(verbose: bool = False) -> None:
    """Configure PROJ/GDAL data paths for Windows Conda, Linux Conda, and system installs.

    This function is safe to call before or after importing osgeo. It sets both
    environment variables and GDAL/OSR runtime config options. On Windows Conda,
    the correct paths are usually:

        %CONDA_PREFIX%\\Library\\share\\proj
        %CONDA_PREFIX%\\Library\\share\\gdal

    not sys.prefix/share/proj.
    """
    global _GDAL_ENV_CONFIGURED

    proj_dir = _find_proj_dir()
    gdal_dir = _find_gdal_data_dir()

    if proj_dir is not None:
        proj_str = str(proj_dir)
        os.environ["PROJ_LIB"] = proj_str
        os.environ["PROJ_DATA"] = proj_str

    if gdal_dir is not None:
        os.environ["GDAL_DATA"] = str(gdal_dir)

    # Import osgeo only after environment variables are set.
    try:
        from osgeo import gdal, osr

        if proj_dir is not None:
            gdal.SetConfigOption("PROJ_LIB", str(proj_dir))
            gdal.SetConfigOption("PROJ_DATA", str(proj_dir))
            try:
                osr.SetPROJSearchPaths([str(proj_dir)])
            except Exception:
                pass

        if gdal_dir is not None:
            gdal.SetConfigOption("GDAL_DATA", str(gdal_dir))

    except Exception:
        # Do not make environment setup fatal at import time; actual GDAL calls
        # will report detailed diagnostics if the installation is broken.
        pass

    if verbose and not _GDAL_ENV_CONFIGURED:
        print(f"[GDAL/PROJ] PROJ_DATA: {proj_dir if proj_dir else 'NOT FOUND'}")
        print(f"[GDAL/PROJ] GDAL_DATA: {gdal_dir if gdal_dir else 'NOT FOUND'}")

    _GDAL_ENV_CONFIGURED = True


def fix_proj_path():
    """Backward-compatible alias used by older code."""
    setup_gdal_environment(verbose=False)


def _gdal_level_name(err_class):
    from osgeo import gdal

    if err_class == gdal.CE_Debug:
        return "Debug"
    if err_class == gdal.CE_Warning:
        return "Warning"
    if err_class == gdal.CE_Failure:
        return "ERROR"
    if err_class == gdal.CE_Fatal:
        return "FATAL"
    return "GDAL"


def gdal_error_handler(err_class, err_num, err_msg):
    """Selectively suppress known noisy non-fatal GDAL warnings."""
    msg = str(err_msg)
    if any(pattern in msg for pattern in _SUPPRESSED_GDAL_MESSAGES):
        return

    if err_class >= 2:
        print(f"{_gdal_level_name(err_class)} {err_num}: {msg}", file=sys.stderr)


def _wrap_gdal_callable(fn):
    @functools.wraps(fn)
    def _wrapped(*args, **kwargs):
        from osgeo import gdal

        gdal.PushErrorHandler(gdal_error_handler)
        try:
            return fn(*args, **kwargs)
        finally:
            try:
                gdal.PopErrorHandler()
            except Exception:
                pass

    return _wrapped


def install_quiet_gdal_wrappers():
    """Install thread-local GDAL warning filtering around Warp/Translate."""
    global _GDAL_WRAPPERS_INSTALLED, _ORIGINAL_GDAL_WARP, _ORIGINAL_GDAL_TRANSLATE

    setup_gdal_environment(verbose=False)

    from osgeo import gdal

    with _GDAL_WRAP_LOCK:
        if _GDAL_WRAPPERS_INSTALLED:
            return

        _ORIGINAL_GDAL_WARP = gdal.Warp
        _ORIGINAL_GDAL_TRANSLATE = gdal.Translate
        gdal.Warp = _wrap_gdal_callable(_ORIGINAL_GDAL_WARP)
        gdal.Translate = _wrap_gdal_callable(_ORIGINAL_GDAL_TRANSLATE)
        _GDAL_WRAPPERS_INSTALLED = True


def setup_gdal_single_thread():
    setup_gdal_environment(verbose=False)
    from osgeo import gdal

    gdal.SetConfigOption("GDAL_NUM_THREADS", "1")
    install_quiet_gdal_wrappers()


# Configure once when this module is imported. Modules that import this before
# `from osgeo import ...` get correct environment variables; modules that import
# it after osgeo still get GDAL/OSR runtime config options.
setup_gdal_environment(verbose=False)
install_quiet_gdal_wrappers()
