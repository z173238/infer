"""GDAL 初始化及进程级全局状态。"""

import threading
from contextlib import contextmanager
from multi_model_registration.common.gdal_env import setup_gdal_environment

setup_gdal_environment(verbose=True)

from osgeo import gdal, gdal_array

_GDAL_CONFIG_LOCK = threading.RLock()
_GDAL_EXCEPTION_LOCK = threading.RLock()
_GDAL_EXCEPTION_USERS = 0
_GDAL_EXCEPTION_RESTORE_ENABLED = False

@contextmanager
def _temporary_gdal_options(options, *, process_wide=False):
    """临时设置 GDAL 选项，并在退出时严格恢复。

    Warp 的读取 worker 必须继承缓存/线程选项，因此外层 Warp 生命周期使用
    process-wide 模式并持有全局锁；单线程辅助调用仍优先使用 thread-local。
    """
    if process_wide:
        with _GDAL_CONFIG_LOCK:
            previous = {
                key: gdal.GetConfigOption(key)
                for key in options
            }
            try:
                for key, value in options.items():
                    gdal.SetConfigOption(key, value)
                yield
            finally:
                for key, value in previous.items():
                    gdal.SetConfigOption(key, value)
        return

    thread_setter = getattr(gdal, "SetThreadLocalConfigOption", None)
    thread_getter = getattr(gdal, "GetThreadLocalConfigOption", None)
    if callable(thread_setter):
        getter = thread_getter if callable(thread_getter) else gdal.GetConfigOption
        previous = {key: getter(key) for key in options}
        try:
            for key, value in options.items():
                thread_setter(key, value)
            yield
        finally:
            for key, value in previous.items():
                thread_setter(key, value)
        return

    with _GDAL_CONFIG_LOCK:
        previous = {key: gdal.GetConfigOption(key) for key in options}
        try:
            for key, value in options.items():
                gdal.SetConfigOption(key, value)
            yield
        finally:
            for key, value in previous.items():
                gdal.SetConfigOption(key, value)

@contextmanager
def _temporary_gdal_exceptions():
    """以引用计数管理 GDAL 异常状态，不在整个耗时 Warp 期间持有全局锁。"""
    global _GDAL_EXCEPTION_USERS, _GDAL_EXCEPTION_RESTORE_ENABLED
    with _GDAL_EXCEPTION_LOCK:
        get_state = getattr(gdal, "GetUseExceptions", None)
        if _GDAL_EXCEPTION_USERS == 0:
            _GDAL_EXCEPTION_RESTORE_ENABLED = (
                bool(get_state()) if callable(get_state) else False
            )
            if not _GDAL_EXCEPTION_RESTORE_ENABLED:
                gdal.UseExceptions()
        _GDAL_EXCEPTION_USERS += 1
    try:
        yield
    finally:
        with _GDAL_EXCEPTION_LOCK:
            _GDAL_EXCEPTION_USERS -= 1
            if _GDAL_EXCEPTION_USERS == 0 and not _GDAL_EXCEPTION_RESTORE_ENABLED:
                disable = getattr(gdal, "DontUseExceptions", None)
                if callable(disable):
                    disable()
