from multi_model_registration.matching.adapters.base import (
    BaseMatcherAdapter,
    empty_match_output,
    normalize_match_output,
)


class XoFTRAdapter(BaseMatcherAdapter):
    """把 XoFTR 的精匹配置信度和批次索引转换为公共输出契约。"""

    def forward(self, batch):
        if batch["image0"].size(0) == 0:
            return empty_match_output(batch)

        output = self.model(batch)
        source = batch if output is None else output
        if source.get("mconf_f") is None:
            raise RuntimeError("XoFTR output is missing its mconf_f confidence")
        if source.get("m_bids") is None:
            raise RuntimeError("XoFTR output is missing its final m_bids batch index")

        # XoFTR 会同时保留粗匹配阶段的 b_ids 和精匹配结束后的 m_bids。
        # 精匹配可能继续删除候选点，因此只有 m_bids 与 mkpts*_f/mconf_f 等长。
        source["batch_indexes"] = source["m_bids"]
        source["model_conf"] = source["mconf_f"]
        return normalize_match_output(source, batch)
