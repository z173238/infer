# -*- coding: utf-8 -*-
"""
Native triangle rasterization accelerator for MatchAnything-IR.

This module intentionally does NOT use torch.utils.cpp_extension, pybind11, or
Ninja. It compiles a tiny C++ shared library directly with g++/clang++ and loads
it through ctypes. The output interpolation path still uses PyTorch grid_sample
inside raster.py, so GPU resampling behavior stays consistent with the original
implementation.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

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


def _compile_flags() -> List[str]:
    if sys.platform.startswith("win"):
        raise RuntimeError("ctypes native TRI fallback currently expects a Unix-like compiler. Use WSL/Linux or install ninja for torch extension builds.")
    flags = ["-O3", "-std=c++17", "-shared", "-fPIC"]
    extra = os.environ.get("MAIR_TRI_NATIVE_CXXFLAGS", "").strip()
    if extra:
        flags.extend(extra.split())
    return flags


def _cache_dir() -> Path:
    base = os.environ.get("MAIR_TRI_NATIVE_CACHE")
    if base:
        d = Path(base).expanduser()
    else:
        d = Path.home() / ".cache" / "multi_model_registration" / "tri_native"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _source_hash(src: Path) -> str:
    h = hashlib.sha1()
    h.update(src.read_bytes())
    h.update("ctypes-v2".encode("utf-8"))
    h.update(" ".join(_compile_flags()).encode("utf-8"))
    return h.hexdigest()[:16]


def _build_shared_library(src: Path, verbose: bool = False) -> Path:
    cxx = _find_compiler()
    key = _source_hash(src)
    out = _cache_dir() / f"mair_tri_raster_core_{key}{_shared_ext()}"
    if out.exists() and out.stat().st_size > 0:
        return out

    tmp = out.with_suffix(out.suffix + ".tmp")
    if tmp.exists():
        try:
            tmp.unlink()
        except OSError:
            pass

    cmd = [cxx, str(src), "-o", str(tmp)] + _compile_flags()
    if verbose:
        print(f"[Warper-TRI Native] Compiling without Ninja: {' '.join(cmd)}")
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        msg = proc.stderr.strip() or proc.stdout.strip() or f"compiler returned {proc.returncode}"
        raise RuntimeError(f"Native TRI compile failed with {cxx}: {msg}")
    tmp.replace(out)
    return out


def _load_native(verbose: bool = False):
    global _NATIVE, _NATIVE_ERROR, _NATIVE_PATH
    if _NATIVE is not None:
        return _NATIVE
    if _NATIVE_ERROR is not None:
        return None
    try:
        src = Path(__file__).resolve().parent / "native" / "tri_raster_core.cpp"
        if not src.exists():
            raise FileNotFoundError(f"Native source not found: {src}")
        lib_path = _build_shared_library(src, verbose=verbose)
        lib = ctypes.CDLL(str(lib_path))
        fn = lib.mair_tri_rasterize_block
        fn.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.c_int,
            ctypes.POINTER(ctypes.c_double), ctypes.c_int,
            ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
            ctypes.c_char_p, ctypes.c_int,
        ]
        fn.restype = ctypes.c_int
        _NATIVE = lib
        _NATIVE_PATH = lib_path
        if verbose:
            print(f"[Warper-TRI Native] Loaded ctypes library: {lib_path}")
        return _NATIVE
    except BaseException as exc:
        _NATIVE_ERROR = exc
        return None


def get_native_error():
    return _NATIVE_ERROR


def get_native_path():
    return _NATIVE_PATH


def is_available() -> bool:
    return _load_native(verbose=os.environ.get("MAIR_TRI_NATIVE_VERBOSE", "0") == "1") is not None


def _as_float64_c(arr: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.float64)


class TriRasterizer:
    """Spatial triangle index + native per-block map generator."""

    def __init__(
        self,
        triangles_ref: np.ndarray,
        transforms: np.ndarray,
        h_global: Optional[np.ndarray],
        src_w: int,
        src_h: int,
        ref_w: int,
        ref_h: int,
        bin_size: int = 2048,
    ) -> None:
        native = _load_native(verbose=os.environ.get("MAIR_TRI_NATIVE_VERBOSE", "0") == "1")
        if native is None:
            raise RuntimeError(f"Native TRI rasterizer unavailable: {_NATIVE_ERROR}")
        if triangles_ref.ndim != 3 or triangles_ref.shape[1:] != (3, 2):
            raise ValueError(f"triangles_ref must be [T,3,2], got {triangles_ref.shape}")
        if transforms.ndim != 3 or transforms.shape[1:] != (2, 3):
            raise ValueError(f"transforms must be [T,2,3], got {transforms.shape}")
        if len(triangles_ref) != len(transforms):
            raise ValueError("triangles_ref and transforms length mismatch")

        self.native = native
        self.fn = native.mair_tri_rasterize_block
        self.triangles_ref = _as_float64_c(triangles_ref)
        self.transforms = _as_float64_c(transforms)
        if h_global is None:
            self.h_global = np.zeros((9,), dtype=np.float64)
            self.has_h_global = 0
        else:
            self.h_global = _as_float64_c(np.asarray(h_global, dtype=np.float64).reshape(3, 3)).reshape(-1)
            self.has_h_global = 1

        self.src_w = int(src_w)
        self.src_h = int(src_h)
        self.ref_w = int(ref_w)
        self.ref_h = int(ref_h)
        self.bin_size = int(max(64, bin_size))
        self._index: Dict[Tuple[int, int], np.ndarray] = {}
        self._build_index()

    def _build_index(self) -> None:
        tris = self.triangles_ref
        min_xy = np.floor(tris.min(axis=1)).astype(np.int64)
        max_xy = np.ceil(tris.max(axis=1)).astype(np.int64)
        bins: Dict[Tuple[int, int], List[int]] = {}
        bs = self.bin_size
        for tid in range(len(tris)):
            x0 = int(min_xy[tid, 0] // bs)
            x1 = int(max_xy[tid, 0] // bs)
            y0 = int(min_xy[tid, 1] // bs)
            y1 = int(max_xy[tid, 1] // bs)
            for by in range(y0, y1 + 1):
                for bx in range(x0, x1 + 1):
                    bins.setdefault((bx, by), []).append(tid)
        self._index = {key: np.asarray(vals, dtype=np.int32) for key, vals in bins.items()}
        print(
            f"[Warper-TRI Native] Spatial index built: "
            f"{len(self.triangles_ref)} triangles, {len(self._index)} bins, bin={self.bin_size}px"
        )

    def _candidate_ids(self, qmin_x: float, qmin_y: float, qmax_x: float, qmax_y: float) -> np.ndarray:
        bs = self.bin_size
        bx0 = int(np.floor(qmin_x / bs))
        bx1 = int(np.floor(qmax_x / bs))
        by0 = int(np.floor(qmin_y / bs))
        by1 = int(np.floor(qmax_y / bs))
        chunks: List[np.ndarray] = []
        for by in range(by0, by1 + 1):
            for bx in range(bx0, bx1 + 1):
                arr = self._index.get((bx, by))
                if arr is not None and arr.size:
                    chunks.append(arr)
        if not chunks:
            return np.empty((0,), dtype=np.int32)
        return np.ascontiguousarray(np.unique(np.concatenate(chunks)), dtype=np.int32)

    def rasterize_block(
        self,
        x: int,
        y: int,
        bw: int,
        bh: int,
        scale_x: float,
        scale_y: float,
        min_rx: float,
        min_ry: float,
    ):
        x0 = float(x)
        y0 = float(y)
        x1 = float(x + max(0, bw - 1))
        y1 = float(y + max(0, bh - 1))
        qxs = [x0 * scale_x + min_rx, x1 * scale_x + min_rx]
        qys = [y0 * scale_y + min_ry, y1 * scale_y + min_ry]
        cand = self._candidate_ids(min(qxs), min(qys), max(qxs), max(qys))
        if cand.size == 0:
            triangles = np.empty((0, 3, 2), dtype=np.float64)
            transforms = np.empty((0, 2, 3), dtype=np.float64)
        else:
            triangles = np.ascontiguousarray(self.triangles_ref[cand], dtype=np.float64)
            transforms = np.ascontiguousarray(self.transforms[cand], dtype=np.float64)

        map_x = np.empty((int(bh), int(bw)), dtype=np.float32)
        map_y = np.empty((int(bh), int(bw)), dtype=np.float32)
        errbuf = ctypes.create_string_buffer(2048)

        ret = self.fn(
            int(bw), int(bh), int(x), int(y),
            float(scale_x), float(scale_y), float(min_rx), float(min_ry),
            triangles.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            transforms.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            int(len(triangles)),
            self.h_global.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            int(self.has_h_global),
            int(self.src_w), int(self.src_h),
            map_x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            map_y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            errbuf,
            ctypes.sizeof(errbuf),
        )
        if ret != 0:
            msg = errbuf.value.decode("utf-8", errors="replace") or f"native rasterizer returned {ret}"
            raise RuntimeError(msg)
        return map_x, map_y
