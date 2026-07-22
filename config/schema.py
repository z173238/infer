from __future__ import annotations

from pathlib import Path
from typing import Any, Dict


REQUIRED_TOP_LEVEL = ("job", "input", "algorithm", "tiling", "infer", "postprocess")


def validate_job_config(config: Dict[str, Any]) -> None:
    missing = [key for key in REQUIRED_TOP_LEVEL if key not in config]
    if missing:
        raise ValueError(f"Missing required config sections: {', '.join(missing)}")

    job = config["job"]
    if not job.get("id"):
        raise ValueError("Config field job.id is required")
    if not job.get("workspace"):
        raise ValueError("Config field job.workspace is required")

    input_cfg = config["input"]
    if not input_cfg.get("tif"):
        raise ValueError("Config field input.tif is required")
    if not input_cfg.get("file_base_name"):
        raise ValueError("Config field input.file_base_name is required")

    algorithm = config["algorithm"]
    if not algorithm.get("name"):
        raise ValueError("Config field algorithm.name is required")

    workspace = Path(job["workspace"])
    if str(workspace).strip() in {"", "/"}:
        raise ValueError("Config field job.workspace must be a concrete job directory")
