"""模型 Backend 的公共能力声明、设备克隆和权重路径工具。"""

import copy
import hashlib
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class BackendCapabilities:
    """Backend 可向调度器声明的运行能力。"""
    supports_batch: bool = True
    supports_async_multi_gpu: bool = True
    clone_modes: tuple = ("deepcopy", "rebuild")


class BaseMatcherBackend:
    """模型构建与多设备副本创建的公共基类。"""
    name = "base"
    implementation = "unknown"
    capabilities = BackendCapabilities()

    def build_model(self, profile, runtime_config):
        raise NotImplementedError

    def clone_for_device(
        self,
        adapter,
        device,
        profile,
        runtime_config,
        adapter_factory=None,
    ):
        # deepcopy 速度快且只加载一次权重；rebuild 更适合不能安全深拷贝的模型。
        if profile.clone_mode == "deepcopy":
            replica = copy.deepcopy(adapter).to(device)
        elif profile.clone_mode == "rebuild":
            if adapter_factory is None:
                raise ValueError("adapter_factory is required for clone_mode='rebuild'")
            replica = adapter_factory(self.build_model(profile, runtime_config)).to(device)
        else:
            raise ValueError(f"Unsupported clone mode: {profile.clone_mode}")
        replica.eval()
        return replica


def project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def resolve_profile_path(path_value):
    """把 Profile 中的相对路径解析到项目根目录。"""
    if path_value is None:
        return None
    path = Path(path_value).expanduser()
    if not path.is_absolute():
        path = project_root() / path
    return path.resolve()


def resolve_checkpoint_path(path_value):
    """只接受 Profile 声明的规范权重路径。"""
    return resolve_profile_path(path_value)


def checkpoint_file_metadata(path: Path):
    """验证权重存在，并返回文件大小和 SHA256 短摘要用于启动日志。"""
    if not path.is_file():
        raise FileNotFoundError(f"Matcher checkpoint not found: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return path.stat().st_size, digest.hexdigest()[:12]
