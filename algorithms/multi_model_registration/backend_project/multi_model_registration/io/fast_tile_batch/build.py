# -*- coding: utf-8 -*-
"""
ctypes native tile batch maker for MatchAnything-IR.

This follows the same deployment style as multi_model_registration/warping/tri_accel.py:
- no torch.utils.cpp_extension
- no pybind11
- no Ninja
- direct g++/clang++ compile to a shared library
- ctypes.CDLL load

Compared with the previous fast_tile_batch prototype, this version does not
require OpenCV C++ headers/pkg-config. GDAL is loaded dynamically at runtime
through dlopen/dlsym, so compiling the native helper only requires a C++
compiler on Linux. DISK mode still needs the runtime GDAL library that the
project already uses through osgeo.gdal.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

_NATIVE = None
_NATIVE_ERROR: Optional[BaseException] = None
_NATIVE_PATH: Optional[Path] = None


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


def _default_gdal_library_name() -> str:
    # Keep this as a runtime hint only. The C++ side also tries common names.
    env_path = os.environ.get("MAIR_GDAL_LIBRARY_PATH", "").strip()
    if env_path:
        return env_path
    found = ctypes.util.find_library("gdal")
    if found:
        return found
    try:
        from osgeo import gdal  # noqa: F401
        # If osgeo imports successfully but ctypes cannot find libgdal, the
        # platform loader usually still knows libgdal.so through rpath/LD paths.
    except Exception:
        pass
    return "libgdal.so"


def _c_string_macro(name: str, value: str) -> str:
    escaped = value.replace('\\', '\\\\').replace('"', '\\"')
    return f'-D{name}="{escaped}"'


def _compile_flags() -> List[str]:
    if sys.platform.startswith("win"):
        raise RuntimeError("ctypes native tile batch maker expects a Unix-like compiler. Use Linux/WSL.")
    flags = [
        "-O3",
        "-std=c++17",
        "-shared",
        "-fPIC",
        "-pthread",
        _c_string_macro("MAIR_DEFAULT_GDAL_LIB", _default_gdal_library_name()),
    ]
    extra = os.environ.get("MAIR_FAST_TILE_NATIVE_CXXFLAGS", "").strip()
    if extra:
        flags.extend(extra.split())
    return flags


def _link_flags() -> List[str]:
    flags: List[str] = []
    if sys.platform.startswith("linux"):
        flags.append("-ldl")
    extra = os.environ.get("MAIR_FAST_TILE_NATIVE_LDFLAGS", "").strip()
    if extra:
        flags.extend(extra.split())
    return flags


def _cache_dir() -> Path:
    base = os.environ.get("MAIR_FAST_TILE_NATIVE_CACHE")
    if base:
        d = Path(base).expanduser()
    else:
        d = Path.home() / ".cache" / "multi_model_registration" / "fast_tile_batch_native"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _source_hash(src: Path) -> str:
    h = hashlib.sha1()
    h.update(src.read_bytes())
    h.update("ctypes-v6-persistent-context-ram-dataset-mask".encode("utf-8"))
    h.update(" ".join(_compile_flags()).encode("utf-8"))
    h.update(" ".join(_link_flags()).encode("utf-8"))
    return h.hexdigest()[:16]


def _build_shared_library(src: Path, verbose: bool = False) -> Path:
    cxx = _find_compiler()
    key = _source_hash(src)
    out = _cache_dir() / f"mair_fast_tile_batch_core_{key}{_shared_ext()}"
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
        print(f"[FastTile Native] Compiling without Ninja/OpenCV: {' '.join(cmd)}")
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        msg = proc.stderr.strip() or proc.stdout.strip() or f"compiler returned {proc.returncode}"
        raise RuntimeError(f"Native fast tile batch compile failed with {cxx}: {msg}")
    tmp.replace(out)
    return out


def _load_native(verbose: bool = False):
    global _NATIVE, _NATIVE_ERROR, _NATIVE_PATH
    if _NATIVE is not None:
        return _NATIVE
    if _NATIVE_ERROR is not None:
        return None
    try:
        src = Path(__file__).resolve().parent / "fast_tile_batch_core.cpp"
        if not src.exists():
            raise FileNotFoundError(f"Native source not found: {src}")
        lib_path = _build_shared_library(src, verbose=verbose)
        lib = ctypes.CDLL(str(lib_path))
        c_ll = ctypes.c_longlong

        create_context = lib.mair_fast_tile_create_context
        create_context.argtypes = [
            ctypes.c_void_p, c_ll, c_ll, c_ll, c_ll, ctypes.c_int, ctypes.c_char_p,
            ctypes.c_void_p, c_ll, c_ll,
            ctypes.c_void_p, c_ll, c_ll, c_ll, c_ll, ctypes.c_int, ctypes.c_char_p,
            ctypes.c_void_p, c_ll, c_ll,
            ctypes.c_int,
            ctypes.c_double, ctypes.c_double,
            c_ll, c_ll, c_ll, c_ll,
            ctypes.c_int, ctypes.c_double, ctypes.c_double,
            ctypes.c_int, ctypes.c_double, ctypes.c_double,
            ctypes.c_int, ctypes.c_double,
            ctypes.c_int, ctypes.c_double,
            ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_double, ctypes.c_double,
            ctypes.c_void_p,
            ctypes.c_int,
        ]
        create_context.restype = ctypes.c_void_p

        make_batch = lib.mair_fast_tile_make_batch_ctx
        make_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p, c_ll,
            ctypes.c_void_p, c_ll,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int,
        ]
        make_batch.restype = ctypes.c_int

        destroy_context = lib.mair_fast_tile_destroy_context
        destroy_context.argtypes = [ctypes.c_void_p]
        destroy_context.restype = None
        _NATIVE = lib
        _NATIVE_PATH = lib_path
        if verbose:
            print(f"[FastTile Native] Loaded ctypes library: {lib_path}")
        return _NATIVE
    except BaseException as exc:
        _NATIVE_ERROR = exc
        return None


def load_library(verbose: bool = False):
    native = _load_native(verbose=verbose or os.environ.get("MAIR_FAST_TILE_NATIVE_VERBOSE", "0") == "1")
    if native is None:
        raise RuntimeError(f"Native fast tile batch maker unavailable: {_NATIVE_ERROR}")
    return native


def get_native_error():
    return _NATIVE_ERROR


def get_native_path():
    return _NATIVE_PATH


def is_available() -> bool:
    return _load_native(verbose=os.environ.get("MAIR_FAST_TILE_NATIVE_VERBOSE", "0") == "1") is not None
