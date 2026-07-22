from __future__ import annotations

import json
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator


@dataclass
class StageMetrics:
    stage: str
    job_id: str
    algorithm: str
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    values: Dict[str, Any] = field(default_factory=dict)

    def finish(self) -> None:
        self.finished_at = time.time()
        self.values["wall_seconds"] = round(self.finished_at - self.started_at, 6)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stage": self.stage,
            "job_id": self.job_id,
            "algorithm": self.algorithm,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            **self.values,
        }


class MetricsWriter:
    def __init__(self, metrics_dir: str | Path):
        self.metrics_dir = Path(metrics_dir)
        self.metrics_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.metrics_dir / "metrics.jsonl"

    def write_stage(self, metrics: StageMetrics) -> None:
        if metrics.finished_at is None:
            metrics.finish()
        data = metrics.to_dict()
        stage_path = self.metrics_dir / f"{metrics.stage}.json"
        stage_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        with self.jsonl_path.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(data, ensure_ascii=False) + "\n")


@contextmanager
def measure_stage(stage: str, job_id: str, algorithm: str) -> Iterator[StageMetrics]:
    metrics = StageMetrics(stage=stage, job_id=job_id, algorithm=algorithm)
    try:
        yield metrics
    finally:
        metrics.finish()
