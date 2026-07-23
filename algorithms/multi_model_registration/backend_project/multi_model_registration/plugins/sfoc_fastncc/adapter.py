"""Output adapter for SFOC/Fast-NCCSFOC."""

from multi_model_registration.matching.adapters.base import (
    BaseMatcherAdapter,
    empty_match_output,
    normalize_match_output,
)


class SFOCFastNCCAdapter(BaseMatcherAdapter):
    def forward(self, batch):
        if batch["image0"].shape[0] == 0:
            return empty_match_output(batch)
        output = self.model(batch)
        return normalize_match_output(output, batch)
