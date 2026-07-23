from multi_model_registration.matching.adapters.base import (
    BaseMatcherAdapter,
    empty_match_output,
    normalize_match_output,
)
from multi_model_registration.matching.roma_gp_stability import patch_roma_gp_modules


class MatchAnythingRomaAdapter(BaseMatcherAdapter):
    def __init__(self, model, runtime_config):
        super().__init__(model, runtime_config)
        patch_roma_gp_modules(self.model, runtime_config)

    def forward(self, batch):
        if batch["image0"].size(0) == 0:
            return empty_match_output(batch)
        output = self.model(batch)
        source = batch if output is None else output
        return normalize_match_output(source, batch)
