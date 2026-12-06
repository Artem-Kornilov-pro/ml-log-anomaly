"""Log template mining with Drain3.

Variable fields (block ids, IPs, paths, numbers) are masked *before* Drain sees the message.
Masked messages are cached: identical masked strings always land in the same Drain cluster,
and Drain never moves a message between clusters, so the cache is exact and lets us parse
the 11M-line HDFS log in minutes instead of tens of minutes.
"""

from __future__ import annotations

import re

import pandas as pd
from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig

# Order matters: block ids and IPs contain digits that the generic number rule would eat.
MASKS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"blk_-?\d+"), "<BLK>"),
    (re.compile(r"/?\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b"), "<IP>"),
    (re.compile(r"(?<![\w<>])/[\w.\-/]+"), "<PATH>"),
    (re.compile(r"(?<![\w<>])-?\d+(?:\.\d+)?(?![\w<>])"), "<NUM>"),
)


def mask(message: str) -> str:
    for pattern, token in MASKS:
        message = pattern.sub(token, message)
    return message


class TemplateParser:
    """Thin stateful wrapper around Drain3 that maps messages to stable integer template ids."""

    def __init__(
        self, sim_threshold: float = 0.5, depth: int = 4, cache_size: int = 200_000
    ) -> None:
        config = TemplateMinerConfig()
        config.drain_sim_th = sim_threshold
        config.drain_depth = depth
        config.masking_instructions = []  # we mask ourselves, see module docstring
        config.parametrize_numeric_tokens = True
        config.profiling_enabled = False
        self._miner = TemplateMiner(config=config)
        self._cache: dict[str, int] = {}
        self._cache_size = cache_size

    def add(self, message: str) -> int:
        masked = mask(message)
        cluster_id = self._cache.get(masked)
        if cluster_id is None:
            cluster_id = self._miner.add_log_message(masked)["cluster_id"]
            if len(self._cache) < self._cache_size:
                self._cache[masked] = cluster_id
        return cluster_id

    def templates(self) -> pd.DataFrame:
        """Final templates (they may have generalised while parsing).

        Occurrence counts are not taken from Drain: cached messages never reach it.
        """
        rows = [
            {"template_id": c.cluster_id, "template": c.get_template()}
            for c in self._miner.drain.clusters
        ]
        return pd.DataFrame(rows).sort_values("template_id").reset_index(drop=True)
