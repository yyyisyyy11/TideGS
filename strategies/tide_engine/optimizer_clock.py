"""Shared 1-based optimizer step clock."""

import operator
from typing import Any


def _positive_index(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer, not bool")
    try:
        result = operator.index(value)
    except TypeError as exc:
        raise TypeError(f"{name} must be an integer") from exc
    if result < 1:
        raise ValueError(f"{name} must be >= 1")
    return int(result)


def optimizer_step_from_iteration(iteration: int, batch_size: int) -> int:
    """Map a 1-based image iteration to the 1-based optimizer step."""

    iteration = _positive_index(iteration, "iteration")
    batch_size = _positive_index(batch_size, "batch_size")
    return (iteration - 1) // batch_size + 1
