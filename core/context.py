from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

from ht_infer.core.artifacts import ArtifactPaths


@dataclass
class JobContext:
    config: Dict[str, Any]
    artifacts: ArtifactPaths

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "JobContext":
        artifacts = ArtifactPaths.from_workspace(config["job"]["workspace"])
        return cls(config=config, artifacts=artifacts)

    @property
    def job_id(self) -> str:
        return str(self.config["job"]["id"])

    @property
    def algorithm_name(self) -> str:
        return str(self.config["algorithm"]["name"])

    @property
    def source_tif(self) -> Path:
        return Path(self.config["input"]["tif"])

    @property
    def file_base_name(self) -> str:
        return str(self.config["input"]["file_base_name"])

    def section(self, name: str) -> Dict[str, Any]:
        value = self.config.get(name, {})
        return value if isinstance(value, dict) else {}
