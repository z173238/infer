from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict


READY_FOR_INFER = "READY_FOR_INFER"
READY_FOR_POSTPROCESS = "READY_FOR_POSTPROCESS"
DONE = "DONE"
FAILED = "FAILED"


def write_status(status_dir: str | Path, name: str, payload: Dict[str, Any] | None = None) -> Path:
    path = Path(status_dir) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if payload is None:
        path.write_text("", encoding="utf-8")
    else:
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def require_status(status_dir: str | Path, name: str) -> None:
    path = Path(status_dir) / name
    if not path.exists():
        raise RuntimeError(f"Required status marker is missing: {path}")


def clear_status(status_dir: str | Path, *names: str) -> None:
    root = Path(status_dir)
    for name in names:
        (root / name).unlink(missing_ok=True)
