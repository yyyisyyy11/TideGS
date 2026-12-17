from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np


DEFAULT_EPOCH_SEED_BASE = 42


@dataclass(frozen=True)
class CameraBatchSchedule:
    iteration: int
    linear_batch_idx: int
    epoch: int
    within_epoch_idx: int
    num_cameras: int
    num_batches: int
    epoch_camera_offset: int
    batch_start_cam: int
    batch_indices: List[int]


def _circular_slice(schedule: Sequence[int], start: int, length: int) -> List[int]:
    num_items = len(schedule)
    if num_items == 0:
        return []
    return [int(schedule[(start + offset) % num_items]) for offset in range(length)]


def rotate_training_schedule(
    training_schedule: Sequence[int],
    start_offset: int,
) -> Tuple[List[int], int]:
    """Rotate a canonical camera schedule without mutating its cached form."""
    if len(training_schedule) == 0:
        raise ValueError("training_schedule must not be empty")
    start_offset = int(start_offset)
    if start_offset < 0:
        raise ValueError(f"start_offset must be non-negative, got {start_offset}")
    effective_offset = start_offset % len(training_schedule)
    rotated = _circular_slice(
        training_schedule,
        effective_offset,
        len(training_schedule),
    )
    return rotated, effective_offset


def validate_trajectory_start_offset(
    schedule_ordering: str,
    start_offset: int,
) -> int:
    schedule_ordering = str(schedule_ordering).lower()
    start_offset = int(start_offset)
    if start_offset < 0:
        raise ValueError(f"start_offset must be non-negative, got {start_offset}")
    if start_offset and schedule_ordering != "trajectory":
        raise ValueError(
            "trajectory start offset is only valid with schedule_ordering=trajectory"
        )
    return start_offset


def get_camera_batch_schedule(
    training_schedule: Sequence[int],
    iteration: int,
    batch_size: int,
    epoch_seed_base: int = DEFAULT_EPOCH_SEED_BASE,
    schedule_ordering: str = "trajectory",
) -> CameraBatchSchedule:
    return CameraBatchScheduler(
        training_schedule, batch_size, epoch_seed_base, schedule_ordering
    ).batch(iteration)


class CameraBatchScheduler:
    """Keep only the current epoch's ordering for one immutable training schedule."""

    def __init__(self, training_schedule, batch_size, epoch_seed_base=DEFAULT_EPOCH_SEED_BASE,
                 schedule_ordering="trajectory"):
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if len(training_schedule) == 0:
            raise ValueError("training_schedule must not be empty")
        self.schedule = training_schedule
        self.batch_size = batch_size
        self.num_batches = -(-len(training_schedule) // batch_size)
        self.seed = epoch_seed_base
        self.ordering = str(schedule_ordering).lower()
        self._epoch = None

    def _start_epoch(self, epoch):
        self._offset = 0
        self._order = self.schedule
        self._batch_order = None
        if self.ordering in ("shuffle", "microbatch_shuffle") or epoch:
            rng = np.random.RandomState(seed=self.seed + epoch)
            if self.ordering == "shuffle":
                self._order = rng.permutation(np.asarray(self.schedule, dtype=np.int64))
            elif self.ordering == "microbatch_shuffle":
                self._batch_order = rng.permutation(self.num_batches)
            else:
                self._offset = int(rng.randint(0, len(self.schedule)))
        self._epoch = epoch

    def batch(self, iteration: int) -> CameraBatchSchedule:
        linear = max(0, (iteration - 1) // self.batch_size)
        epoch, within = divmod(linear, self.num_batches)
        if epoch != self._epoch:
            self._start_epoch(epoch)
        slot = within if self._batch_order is None else int(self._batch_order[within])
        start = (slot * self.batch_size + self._offset) % len(self.schedule)
        return CameraBatchSchedule(
            iteration=iteration, linear_batch_idx=linear, epoch=epoch,
            within_epoch_idx=within, num_cameras=len(self.schedule), num_batches=self.num_batches,
            epoch_camera_offset=self._offset, batch_start_cam=start,
            batch_indices=_circular_slice(self._order, start, self.batch_size),
        )


def get_current_and_next_camera_batches(
    training_schedule: Sequence[int],
    iteration: int,
    batch_size: int,
    epoch_seed_base: int = DEFAULT_EPOCH_SEED_BASE,
    schedule_ordering: str = "trajectory",
) -> Tuple[CameraBatchSchedule, CameraBatchSchedule]:
    scheduler = CameraBatchScheduler(
        training_schedule, batch_size, epoch_seed_base, schedule_ordering
    )
    return scheduler.batch(iteration), scheduler.batch(iteration + batch_size)
