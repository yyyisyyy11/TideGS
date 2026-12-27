"""Small, backend-independent helpers for tile scheduling diagnostics.

The pinned gsplat rasterizer currently owns the CUDA launch order.  These
helpers keep the TideGS policy deterministic and provide a stable interface
for a backend that supports an explicit tile permutation.  They intentionally
do not alter the default rasterization path.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence


def heavy_first_order(pair_counts: Sequence[int] | Iterable[int]) -> list[int]:
    """Return a stable tile permutation sorted by descending pair count.

    Equal-cost tiles retain their original tile id.  The function accepts any
    finite integer-like sequence and returns plain Python indices so it can be
    used by both CPU scheduling code and test doubles without importing torch.
    """

    counts = [int(value) for value in pair_counts]
    return sorted(range(len(counts)), key=lambda tile_id: (-counts[tile_id], tile_id))


def tile_load_summary(pair_counts: Sequence[int] | Iterable[int]) -> dict[str, float | int]:
    """Summarize tile workload for metrics and ablation reports."""

    # Percentiles use the same nearest-rank convention as the TideGS runtime
    # summaries.  Keep the data ascending so P95/P99 describe the heavy tail.
    counts = sorted(int(value) for value in pair_counts)
    if not counts:
        return {
            "tile_count": 0,
            "tile_pairs_total": 0,
            "tile_pairs_max": 0,
            "tile_pairs_p50": 0.0,
            "tile_pairs_p95": 0.0,
            "tile_pairs_p99": 0.0,
            "tile_load_imbalance": 0.0,
        }

    def quantile(q: float) -> float:
        index = min(
            len(counts) - 1,
            max(0, int(math.ceil(float(q) * len(counts))) - 1),
        )
        return float(counts[index])

    mean = sum(counts) / float(len(counts))
    return {
        "tile_count": len(counts),
        "tile_pairs_total": int(sum(counts)),
        "tile_pairs_max": int(counts[-1]),
        "tile_pairs_p50": quantile(0.50),
        "tile_pairs_p95": quantile(0.95),
        "tile_pairs_p99": quantile(0.99),
        "tile_load_imbalance": float(counts[-1] / mean) if mean > 0.0 else 0.0,
    }


__all__ = ["heavy_first_order", "tile_load_summary"]
