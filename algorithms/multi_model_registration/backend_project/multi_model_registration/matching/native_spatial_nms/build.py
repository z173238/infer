# -*- coding: utf-8 -*-
"""
ctypes native Spatial NMS for MatchAnything-IR.

Same deployment style as the existing ctypes native helpers:
- no torch.utils.cpp_extension
- no pybind11
- no Ninja
- direct g++/clang++ compile to a shared library
- ctypes.CDLL load

This helper has no GDAL/OpenCV dependency. A C++ compiler is enough.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Optional

_NATIVE = None
_NATIVE_ERROR: Optional[BaseException] = None
_NATIVE_PATH: Optional[Path] = None
_LOAD_LOCK = threading.RLock()


def _shared_ext() -> str:
    if sys.platform.startswith("win"):
        return ".dll"
    if sys.platform == "darwin":
        return ".dylib"
    return ".so"


def _find_compiler() -> str:
    env_cxx = os.environ.get("CXX")
    candidates = [env_cxx] if env_cxx else []
    candidates += ["g++", "clang++", "c++"]
    for cxx in candidates:
        if cxx and shutil.which(cxx):
            return cxx
    raise RuntimeError("No C++ compiler found. Install g++/clang++ or set CXX=/path/to/compiler.")


def _compile_flags():
    if sys.platform.startswith("win"):
        raise RuntimeError("ctypes native spatial NMS expects a Unix-like compiler. Use Linux/WSL.")
    flags = ["-O3", "-std=c++17", "-shared", "-fPIC"]
    extra = os.environ.get("MAIR_SPATIAL_NMS_CXXFLAGS", "").strip()
    if extra:
        flags.extend(extra.split())
    return flags


def _link_flags():
    extra = os.environ.get("MAIR_SPATIAL_NMS_LDFLAGS", "").strip()
    return extra.split() if extra else []


def _cache_dir() -> Path:
    base = os.environ.get("MAIR_SPATIAL_NMS_CACHE")
    if base:
        d = Path(base).expanduser()
    else:
        d = Path.home() / ".cache" / "multi_model_registration" / "spatial_nms_native"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _source_hash(src: Path) -> str:
    h = hashlib.sha1()
    h.update(src.read_bytes())
    h.update("ctypes-spatial-nms-v1-presorted".encode("utf-8"))
    h.update(" ".join(_compile_flags()).encode("utf-8"))
    h.update(" ".join(_link_flags()).encode("utf-8"))
    return h.hexdigest()[:16]


def _build_shared_library(src: Path, verbose: bool = False) -> Path:
    cxx = _find_compiler()
    key = _source_hash(src)
    out = _cache_dir() / f"mair_spatial_nms_core_{key}{_shared_ext()}"
    if out.exists() and out.stat().st_size > 0:
        return out

    tmp = out.with_suffix(out.suffix + f".{os.getpid()}.tmp")
    if tmp.exists():
        try:
            tmp.unlink()
        except OSError:
            pass

    cmd = [cxx, str(src), "-o", str(tmp)] + _compile_flags() + _link_flags()
    if verbose:
        print(f"[SpatialNMS Native] Compiling without Ninja: {' '.join(cmd)}")
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        msg = proc.stderr.strip() or proc.stdout.strip() or f"compiler returned {proc.returncode}"
        raise RuntimeError(f"Native spatial NMS compile failed with {cxx}: {msg}")
    tmp.replace(out)
    return out


def _load_native(verbose: bool = False, force_retry: bool = False):
    global _NATIVE, _NATIVE_ERROR, _NATIVE_PATH
    with _LOAD_LOCK:
        if _NATIVE is not None:
            return _NATIVE
        if force_retry:
            _NATIVE_ERROR = None
            _NATIVE_PATH = None
        elif _NATIVE_ERROR is not None:
            return None
        try:
            src = Path(__file__).resolve().parent / "spatial_nms_core.cpp"
            if not src.exists():
                raise FileNotFoundError(f"Native source not found: {src}")
            lib_path = _build_shared_library(src, verbose=verbose)
            lib = ctypes.CDLL(str(lib_path))
            fn = lib.mair_spatial_nms_presorted
            c_ll = ctypes.c_longlong
            fn.argtypes = [
                ctypes.c_void_p,  # kpts0, double[N,2]
                ctypes.c_void_p,  # keep indices int64[N]
                c_ll,             # N
                ctypes.c_int,     # grid_size
                ctypes.c_int,     # max_pts_per_grid
                ctypes.c_void_p,  # kept count int64[1]
            ]
            fn.restype = ctypes.c_int
            _NATIVE = lib
            _NATIVE_PATH = lib_path
            if verbose:
                print(f"[SpatialNMS Native] Loaded ctypes library: {lib_path}")
            return _NATIVE
        except BaseException as exc:
            _NATIVE_ERROR = exc
            return None


def load_library(verbose: bool = False, force_retry: bool = False):
    native = _load_native(verbose=verbose, force_retry=force_retry)
    if native is None:
        raise RuntimeError(f"Native spatial NMS unavailable: {_NATIVE_ERROR}")
    return native


def get_native_error():
    return _NATIVE_ERROR


def get_native_path():
    return _NATIVE_PATH


def is_available() -> bool:
    return _load_native(verbose=False) is not None
