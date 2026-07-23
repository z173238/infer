import os
import sys
import threading

import torch

from torch.utils.data import DataLoader
from osgeo import gdal

# ==========================================
# 优先使用 cuSOLVER，避免 PyTorch 走 MAGMA batched routines 时刷底层 warning。
# 这比 fd 级 stdout/stderr 过滤更干净，不会破坏 tqdm 进度条。
# 如需关闭，可在 config.py 中设置 MATCHER_PREFER_CUSOLVER = False。
# ==========================================
def _prefer_cusolver_linalg_backend(enabled=True):
    try:
        # cuSOLVER is NVIDIA-specific. ROCm/HIP builds still expose torch.cuda,
        # but preferred_linalg_library('cusolver') is not meaningful there.
        if getattr(torch.version, "hip", None):
            return
        if bool(enabled) and torch.cuda.is_available():
            preferred = getattr(torch.backends.cuda, 'preferred_linalg_library', None)
            if callable(preferred):
                preferred('cusolver')
    except Exception:
        # 兼容旧版 PyTorch：没有该接口时保持默认后端，不影响主流程。
        pass

_NATIVE_OUTPUT_SUPPRESS_LOCK = threading.Lock()


class _NativeOutputSilencer:
    def __init__(self, enabled=False, suppress_stdout=True, suppress_stderr=True):
        self.enabled = bool(enabled)
        self.suppress_stdout = bool(suppress_stdout)
        self.suppress_stderr = bool(suppress_stderr)
        self._devnull_fd = None
        self._saved = []

    def __enter__(self):
        if not self.enabled:
            return self
        _NATIVE_OUTPUT_SUPPRESS_LOCK.acquire()
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:
            pass
        self._devnull_fd = os.open(os.devnull, os.O_WRONLY)
        for fd, use_it in ((1, self.suppress_stdout), (2, self.suppress_stderr)):
            if use_it:
                saved_fd = os.dup(fd)
                self._saved.append((fd, saved_fd))
                os.dup2(self._devnull_fd, fd)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if not self.enabled:
            return False
        for fd, saved_fd in reversed(self._saved):
            try:
                os.dup2(saved_fd, fd)
            finally:
                os.close(saved_fd)
        self._saved = []
        if self._devnull_fd is not None:
            os.close(self._devnull_fd)
            self._devnull_fd = None
        _NATIVE_OUTPUT_SUPPRESS_LOCK.release()
        return False



# ==========================================
# fd 级 native warning 过滤器：只吞掉指定底层库刷屏 warning，其它 stdout/stderr 正常透传
# 用途：屏蔽类似 MAGMA/BLAS/OpenCV 后端直接写到 fd=1/fd=2 的 warning：
#   WARNING batched routines are designed for small sizes...
# 普通 Python warnings.filterwarnings 对这种 native 输出无效；v5 同时支持 stdout 和 stderr。
# ==========================================
class _NativeWarningSpamFilter:
    _KEYWORDS = (
        "batched routines are designed for small sizes",
        "Native/Hybrid classical routines",
    )

    def __init__(self, enabled=True, fd=2):
        self.enabled = bool(enabled)
        self.fd = int(fd)
        self._saved_fd = None
        self._pipe_r = None
        self._pipe_w = None
        self._thread = None

    @staticmethod
    def _is_separator(line_text):
        s = line_text.strip()
        return len(s) >= 20 and set(s) <= {"="}

    @classmethod
    def _is_target_warning_line(cls, line_text):
        return any(k in line_text for k in cls._KEYWORDS)

    def __enter__(self):
        if not self.enabled:
            return self

        try:
            if self.fd == 1:
                sys.stdout.flush()
            elif self.fd == 2:
                sys.stderr.flush()
        except Exception:
            pass

        self._saved_fd = os.dup(self.fd)
        self._pipe_r, self._pipe_w = os.pipe()
        os.dup2(self._pipe_w, self.fd)
        os.close(self._pipe_w)
        self._pipe_w = None

        self._thread = threading.Thread(
            target=self._filter_loop,
            name=f"NativeWarningSpamFilter-fd{self.fd}",
            daemon=True
        )
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if not self.enabled:
            return False

        try:
            if self.fd == 1:
                sys.stdout.flush()
            elif self.fd == 2:
                sys.stderr.flush()
        except Exception:
            pass

        try:
            os.dup2(self._saved_fd, self.fd)
        finally:
            try:
                os.close(self._saved_fd)
            except Exception:
                pass
            self._saved_fd = None

        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        return False

    def _write_original(self, data):
        if not data:
            return
        try:
            os.write(self._saved_fd, data)
        except Exception:
            pass

    def _filter_loop(self):
        """
        逐行过滤目标 warning block，同时尽量不破坏 tqdm 的 carriage-return 进度条。

        关键点：
        - 目标 warning 一定包含换行，所以按行识别并丢弃。
        - tqdm 常用 \r 原地刷新且不一定立刻有 \n；如果长期缓存会导致进度条卡住。
          因此遇到不含目标 warning 的 \r 片段，立即透传。
        - 如果 warning 写到 stdout 而不是 stderr，fd=1 外层过滤器也能吞掉。
        """
        pending_separator = None
        dropping_warning_block = False
        buf = b""

        try:
            while True:
                try:
                    chunk = os.read(self._pipe_r, 4096)
                except OSError:
                    break
                if not chunk:
                    break
                buf += chunk

                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    line += b"\n"
                    text = line.decode("utf-8", errors="ignore")

                    if dropping_warning_block:
                        if self._is_separator(text):
                            dropping_warning_block = False
                        continue

                    if self._is_separator(text):
                        if pending_separator is not None:
                            self._write_original(pending_separator)
                        pending_separator = line
                        continue

                    if self._is_target_warning_line(text):
                        pending_separator = None
                        dropping_warning_block = True
                        continue

                    if pending_separator is not None:
                        self._write_original(pending_separator)
                        pending_separator = None
                    self._write_original(line)

                # tqdm 进度条通常用 \r 不换行。不要长时间缓存，否则看起来像“进度条卡住”。
                if buf and (b"\r" in buf) and not any(k.encode("utf-8") in buf for k in self._KEYWORDS):
                    if pending_separator is not None:
                        self._write_original(pending_separator)
                        pending_separator = None
                    self._write_original(buf)
                    buf = b""

                # 避免极端情况下无换行普通输出无限增长。
                if len(buf) > 65536 and not any(k.encode("utf-8") in buf for k in self._KEYWORDS):
                    if pending_separator is not None:
                        self._write_original(pending_separator)
                        pending_separator = None
                    self._write_original(buf)
                    buf = b""

            if buf:
                text = buf.decode("utf-8", errors="ignore")
                if not self._is_target_warning_line(text):
                    if pending_separator is not None:
                        self._write_original(pending_separator)
                        pending_separator = None
                    self._write_original(buf)
            elif pending_separator is not None:
                self._write_original(pending_separator)
        finally:
            try:
                os.close(self._pipe_r)
            except Exception:
                pass
            self._pipe_r = None


class _NativeWarningSpamFilterBoth:
    """同时过滤 stdout(fd=1) 和 stderr(fd=2)。用于 native 库绕过 Python sys.stderr 的情况。"""
    def __init__(self, enabled=True):
        self.enabled = bool(enabled)
        self._f1 = _NativeWarningSpamFilter(enabled=self.enabled, fd=1)
        self._f2 = _NativeWarningSpamFilter(enabled=self.enabled, fd=2)

    def __enter__(self):
        if not self.enabled:
            return self
        self._f1.__enter__()
        self._f2.__enter__()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if not self.enabled:
            return False
        # 逆序恢复，尽量保持 fd 状态干净。
        self._f2.__exit__(exc_type, exc_val, exc_tb)
        self._f1.__exit__(exc_type, exc_val, exc_tb)
        return False
