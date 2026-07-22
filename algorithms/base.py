from __future__ import annotations

from abc import ABC, abstractmethod

from ht_infer.core.context import JobContext
from ht_infer.core.metrics import StageMetrics


class Algorithm(ABC):
    name: str

    def preprocess(self, context: JobContext, metrics: StageMetrics) -> None:
        raise NotImplementedError(f"{self.name} does not implement preprocess")

    @abstractmethod
    def infer(self, context: JobContext, metrics: StageMetrics) -> None:
        raise NotImplementedError

    def postprocess(self, context: JobContext, metrics: StageMetrics) -> None:
        raise NotImplementedError(f"{self.name} does not implement postprocess")
