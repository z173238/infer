"""XoFTR 推理插件入口；通过 __getattr__ 延迟导入重量级 Torch 模型。"""

from .config import default_xoftr_config

__all__ = ["XoFTR", "default_xoftr_config"]


def __getattr__(name):
    # 读取配置时不需要安装/导入 Torch，只有真正构建模型才加载 xoftr.py。
    if name == "XoFTR":
        from .xoftr import XoFTR

        return XoFTR
    raise AttributeError(name)
