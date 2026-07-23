from multi_model_registration.matching.adapters.base import (
    BaseMatcherAdapter,
    empty_match_output,
    normalize_match_output,
)


class LoFTRIRAdapter(BaseMatcherAdapter):
    def forward(self, batch):
        if batch["image0"].size(0) == 0:
            return empty_match_output(batch)
        output = self.model(batch)
        source = batch if output is None else output
        return normalize_match_output(source, batch)
