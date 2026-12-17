"""Deterministic CPU planning for Gaussian-sharded TideGS batches."""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import asdict, dataclass, field, replace
from heapq import heappop, heappush
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .resident_policy import compute_topc_resident_transition, compute_passthrough_resident_transition


_PLANNER_RESIDENT_POLICIES = {
    "passthrough_active_set",
    "topc_strict",
    "topc_balanced",
}


def rows_in_block(block_id: int, total_points: int, block_size: int) -> int:
    start = int(block_id) * int(block_size)
    return max(0, min(int(block_size), int(total_points) - start))


def build_balanced_block_owner(
    *,
    num_blocks: int,
    total_points: int,
    block_size: int,
    world_size: int,
    visibility_counts: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """Assign every block once using deterministic largest-processing-time scheduling."""
    if num_blocks < 0 or total_points < 0 or block_size <= 0 or world_size <= 0:
        raise ValueError("Invalid block-owner dimensions")
    if visibility_counts is not None and len(visibility_counts) != num_blocks:
        raise ValueError("visibility_counts must contain one value per block")

    weights = []
    for block_id in range(num_blocks):
        rows = rows_in_block(block_id, total_points, block_size)
        visibility = 0 if visibility_counts is None else max(0, int(visibility_counts[block_id]))
        weights.append(rows * (1 + visibility))

    owner = np.full((num_blocks,), -1, dtype=np.int32)
    rank_loads = [0 for _ in range(world_size)]
    rank_counts = [0 for _ in range(world_size)]
    for block_id in sorted(range(num_blocks), key=lambda value: (-weights[value], value)):
        rank = min(range(world_size), key=lambda value: (rank_loads[value], rank_counts[value], value))
        owner[block_id] = rank
        rank_loads[rank] += weights[block_id]
        rank_counts[rank] += 1
    validate_block_owner(owner, num_blocks=num_blocks, world_size=world_size)
    return owner


def build_stable_block_owner(*, num_blocks: int, world_size: int) -> np.ndarray:
    """Assign blocks once with deterministic round-robin ownership."""
    if num_blocks < 0 or world_size <= 0:
        raise ValueError("Invalid block-owner dimensions")
    owner = np.arange(int(num_blocks), dtype=np.int64) % int(world_size)
    owner = owner.astype(np.int32, copy=False)
    validate_block_owner(owner, num_blocks=num_blocks, world_size=world_size)
    return owner


def validate_block_owner(owner: Sequence[int], *, num_blocks: int, world_size: int) -> None:
    values = np.asarray(owner, dtype=np.int64)
    if values.shape != (int(num_blocks),):
        raise ValueError(f"Expected block_owner shape {(int(num_blocks),)}, got {values.shape}")
    invalid = np.flatnonzero((values < 0) | (values >= int(world_size)))
    if invalid.size:
        raise ValueError(f"Invalid block owners at indices {invalid[:8].tolist()}")


def assign_cameras_balanced(
    *,
    camera_ids: Sequence[int],
    camera_blocks: Mapping[int, Sequence[int]],
    block_rows: Sequence[int],
    world_size: int,
    active_union: Optional[set[int]] = None,
) -> List[List[int]]:
    """Optionally collect the visible union while counting each camera's rows."""
    if world_size <= 0 or len(camera_ids) % world_size != 0:
        raise ValueError("Global camera count must be divisible by world_size")
    slots_per_rank = len(camera_ids) // world_size
    assignments: List[List[int]] = [[] for _ in range(world_size)]
    # Already a heap in rank order. Preserve the (load, count, rank) tie break.
    eligible = [(0, 0, rank) for rank in range(world_size)]
    original_position = {int(camera_id): position for position, camera_id in enumerate(camera_ids)}

    costs = {}
    for camera_id in original_position:
        cost = 0
        for value in camera_blocks.get(camera_id, ()):
            block_id = int(value)
            if 0 <= block_id < len(block_rows):
                cost += int(block_rows[block_id])
                if active_union is not None:
                    active_union.add(block_id)
        costs[camera_id] = cost

    ordered = sorted(
        (int(camera_id) for camera_id in camera_ids),
        key=lambda camera_id: (-costs[camera_id], original_position[camera_id], camera_id),
    )
    for camera_id in ordered:
        load, used, rank = heappop(eligible)
        assignments[rank].append(camera_id)
        if used + 1 < slots_per_rank:
            heappush(eligible, (load + costs[camera_id], used + 1, rank))

    for rank in range(world_size):
        assignments[rank].sort(key=lambda camera_id: original_position[camera_id])
    return assignments


@dataclass(frozen=True)
class TopCResidency:
    """Published once at preview. These lists are shared read-only until batch retirement."""

    iteration: int
    epoch: int
    global_camera_ids: List[int]
    rank_resident_blocks: List[List[int]]
    global_resident_blocks: List[int]
    stream_in_blocks: List[int]
    evict_blocks: List[int]


@dataclass(frozen=True)
class DistributedBatchPlan:
    iteration: int
    epoch: int
    global_camera_ids: List[int]
    rank_camera_ids: List[List[int]]
    rank_resident_blocks: List[List[int]]
    rank_active_blocks: List[List[int]]
    global_active_blocks: List[int] = field(default_factory=list)
    global_resident_blocks: List[int] = field(default_factory=list)
    stream_in_blocks: List[int] = field(default_factory=list)
    evict_blocks: List[int] = field(default_factory=list)
    block_cull_ms: float = 0.0
    block_cull_backend: str = "cpu"
    block_cull_gpu_kernel_ms: float = 0.0
    block_cull_gpu_d2h_ms: float = 0.0
    block_cull_cache_hit_cameras: int = 0
    block_cull_gpu_cameras: int = 0
    block_cull_output_blocks: int = 0
    plan_ms: float = 0.0
    predicted_stream_in_blocks: int = 0
    prediction_missing_blocks: Optional[int] = 0
    prediction_extra_blocks: Optional[int] = 0
    prediction_replanned: int = 0
    plan_resolution: str = "initial"
    prediction_repair_ms: float = 0.0
    prediction_exact_plan_ms: float = 0.0
    rank_gradient_active_blocks: Optional[List[List[int]]] = None
    global_gradient_active_blocks: Optional[List[int]] = None
    rank_owner_active_rows: Optional[List[int]] = None
    rank_participation_rows: Optional[List[int]] = None
    active_resident_count: Optional[int] = None

    def __post_init__(self) -> None:
        world_size = len(self.rank_camera_ids)
        if self.rank_gradient_active_blocks is None:
            object.__setattr__(
                self,
                "rank_gradient_active_blocks",
                [list(values) for values in self.rank_active_blocks],
            )
        if self.global_gradient_active_blocks is None:
            object.__setattr__(
                self,
                "global_gradient_active_blocks",
                list(self.global_active_blocks),
            )
        if self.rank_owner_active_rows is None:
            object.__setattr__(
                self,
                "rank_owner_active_rows",
                [0 for _ in range(world_size)],
            )
        if self.rank_participation_rows is None:
            object.__setattr__(
                self,
                "rank_participation_rows",
                [max(1, int(value)) for value in self.rank_owner_active_rows],
            )
        rank_fields = {
            "rank_resident_blocks": self.rank_resident_blocks,
            "rank_active_blocks": self.rank_active_blocks,
            "rank_gradient_active_blocks": self.rank_gradient_active_blocks,
            "rank_owner_active_rows": self.rank_owner_active_rows,
            "rank_participation_rows": self.rank_participation_rows,
        }
        for name, values in rank_fields.items():
            if values is None or len(values) != world_size:
                raise ValueError(f"{name} must contain one entry per rank")
        if any(int(value) < 0 for value in self.rank_owner_active_rows):
            raise ValueError("rank_owner_active_rows must be non-negative")
        if [int(value) for value in self.rank_participation_rows] != [
            max(1, int(value)) for value in self.rank_owner_active_rows
        ]:
            raise ValueError(
                "rank_participation_rows must equal max(1, rank_owner_active_rows)"
            )

    @property
    def global_s1_camera_ids(self) -> List[int]:
        return self.global_camera_ids

    @property
    def rank_s1_camera_ids(self) -> List[List[int]]:
        return self.rank_camera_ids

    def topc_residency(self) -> TopCResidency:
        return TopCResidency(
            self.iteration, self.epoch, self.global_camera_ids, self.rank_resident_blocks,
            self.global_resident_blocks, self.stream_in_blocks, self.evict_blocks,
        )

    def active_update(self) -> Dict[str, object]:
        # Gradient eligibility is identical to visibility for this planner.
        return dict(
            iteration=self.iteration,
            rank_camera_ids=self.rank_camera_ids,
            rank_active_blocks=self.rank_active_blocks,
            global_active_blocks=self.global_active_blocks,
            rank_owner_active_rows=self.rank_owner_active_rows,
            active_resident_count=self.active_resident_count,
        )

    @classmethod
    def with_active_update(cls, preview, update: Mapping[str, object]) -> "DistributedBatchPlan":
        if update["iteration"] != preview.iteration:
            raise ValueError("Active update does not match preview iteration")
        return cls(
            epoch=preview.epoch,
            global_camera_ids=preview.global_camera_ids,
            rank_resident_blocks=preview.rank_resident_blocks,
            global_resident_blocks=preview.global_resident_blocks,
            stream_in_blocks=preview.stream_in_blocks,
            evict_blocks=preview.evict_blocks,
            rank_gradient_active_blocks=update["rank_active_blocks"],
            global_gradient_active_blocks=update["global_active_blocks"],
            **update,
        )

    def to_dict(self) -> Dict[str, object]:
        value = asdict(self)
        value["global_s1_camera_ids"] = list(self.global_s1_camera_ids)
        value["rank_s1_camera_ids"] = [
            list(values) for values in self.rank_s1_camera_ids
        ]
        return value

    @classmethod
    def from_dict(cls, value: Mapping[str, object]) -> "DistributedBatchPlan":
        global_camera_source = (
            value["global_camera_ids"]
            if "global_camera_ids" in value
            else value["global_s1_camera_ids"]
        )
        rank_camera_source = (
            value["rank_camera_ids"]
            if "rank_camera_ids" in value
            else value["rank_s1_camera_ids"]
        )
        global_camera_ids = [
            int(v) for v in global_camera_source
        ]
        rank_camera_ids = [
            [int(v) for v in values]
            for values in rank_camera_source
        ]
        if "global_s1_camera_ids" in value and global_camera_ids != [
            int(v) for v in value["global_s1_camera_ids"]
        ]:
            raise ValueError("global_camera_ids and global_s1_camera_ids differ")
        if "rank_s1_camera_ids" in value and rank_camera_ids != [
            [int(v) for v in values] for values in value["rank_s1_camera_ids"]
        ]:
            raise ValueError("rank_camera_ids and rank_s1_camera_ids differ")

        rank_active_blocks = [
            [int(v) for v in values] for values in value["rank_active_blocks"]
        ]
        rank_resident_blocks = [
            [int(v) for v in values] for values in value["rank_resident_blocks"]
        ]
        global_active_blocks = (
            [int(v) for v in value["global_active_blocks"]]
            if "global_active_blocks" in value
            else sorted({block for values in rank_active_blocks for block in values})
        )
        world_size = len(rank_camera_ids)
        return cls(
            iteration=int(value["iteration"]),
            epoch=int(value["epoch"]),
            global_camera_ids=global_camera_ids,
            rank_camera_ids=rank_camera_ids,
            rank_resident_blocks=rank_resident_blocks,
            rank_active_blocks=rank_active_blocks,
            global_active_blocks=global_active_blocks,
            rank_gradient_active_blocks=[
                [int(v) for v in values]
                for values in value.get(
                    "rank_gradient_active_blocks", rank_active_blocks
                )
            ],
            global_gradient_active_blocks=[
                int(v)
                for v in value.get(
                    "global_gradient_active_blocks", global_active_blocks
                )
            ],
            rank_owner_active_rows=[
                int(v)
                for v in value.get(
                    "rank_owner_active_rows",
                    [0 for _ in range(world_size)],
                )
            ],
            rank_participation_rows=[
                int(v)
                for v in value.get(
                    "rank_participation_rows",
                    [1 for _ in range(world_size)],
                )
            ],
            global_resident_blocks=(
                [int(v) for v in value["global_resident_blocks"]]
                if "global_resident_blocks" in value
                else sorted({block for values in rank_resident_blocks for block in values})
            ),
            active_resident_count=value.get("active_resident_count"),
            stream_in_blocks=[int(v) for v in value.get("stream_in_blocks", [])],
            evict_blocks=[int(v) for v in value.get("evict_blocks", [])],
            block_cull_ms=float(value.get("block_cull_ms", 0.0)),
            block_cull_backend=str(value.get("block_cull_backend", "cpu")),
            block_cull_gpu_kernel_ms=float(
                value.get("block_cull_gpu_kernel_ms", 0.0)
            ),
            block_cull_gpu_d2h_ms=float(value.get("block_cull_gpu_d2h_ms", 0.0)),
            block_cull_cache_hit_cameras=int(
                value.get("block_cull_cache_hit_cameras", 0)
            ),
            block_cull_gpu_cameras=int(value.get("block_cull_gpu_cameras", 0)),
            block_cull_output_blocks=int(value.get("block_cull_output_blocks", 0)),
            plan_ms=float(value.get("plan_ms", 0.0)),
            predicted_stream_in_blocks=int(
                value.get("predicted_stream_in_blocks", 0)
            ),
            prediction_missing_blocks=(
                None if value.get("prediction_missing_blocks", 0) is None
                else int(value.get("prediction_missing_blocks", 0))
            ),
            prediction_extra_blocks=(
                None if value.get("prediction_extra_blocks", 0) is None
                else int(value.get("prediction_extra_blocks", 0))
            ),
            prediction_replanned=int(value.get("prediction_replanned", 0)),
            plan_resolution=str(value.get("plan_resolution", "initial")),
            prediction_repair_ms=float(value.get("prediction_repair_ms", 0.0)),
            prediction_exact_plan_ms=float(
                value.get("prediction_exact_plan_ms", 0.0)
            ),
        )


@dataclass(frozen=True)
class DistributedPlannerState:
    resident: Sequence[int]
    active: Tuple[int, ...]
    recency: Dict[int, float]


@dataclass(frozen=True)
class _ActiveLayout:
    global_camera_ids: List[int]
    rank_camera_ids: List[List[int]]
    global_active: List[int]
    camera_blocks: Dict[int, List[int]]


class DistributedBatchPlanner:
    def __init__(
        self,
        *,
        block_owner: Sequence[int],
        total_points: int,
        block_size: int,
        world_size: int,
        resident_capacity_blocks: int,
        resident_lambda: float,
        resident_recency_decay: float,
        balanced_seed_fraction: float,
        camera_assignment: str = "gaussian_balanced",
        resident_selection_policy: str = "topc_balanced",
    ):
        policy = str(resident_selection_policy).strip().lower()
        if policy == "topc":
            policy = "topc_strict"
        if policy not in _PLANNER_RESIDENT_POLICIES:
            raise ValueError(
                f"Unsupported distributed resident_selection_policy={resident_selection_policy!r}; "
                f"expected one of {sorted(_PLANNER_RESIDENT_POLICIES)}"
            )
        self.resident_selection_policy = policy
        self.balanced_camera_seeds = self.resident_selection_policy == "topc_balanced"
        self.enforce_next_active_coverage = True
        self.block_owner = np.asarray(block_owner, dtype=np.int32)
        self.total_points = int(total_points)
        self.block_size = int(block_size)
        self.world_size = int(world_size)
        self.capacity = int(resident_capacity_blocks)
        if policy == "passthrough_active_set" and self.capacity != -1:
            raise ValueError("Uncapped active-set planning requires capacity -1")
        self.resident_lambda = float(resident_lambda)
        self.recency_decay = float(resident_recency_decay)
        self.balanced_seed_fraction = float(balanced_seed_fraction)
        self.camera_assignment = str(camera_assignment).lower()
        validate_block_owner(
            self.block_owner,
            num_blocks=len(self.block_owner),
            world_size=self.world_size,
        )
        self._block_rows = [
            rows_in_block(block_id, self.total_points, self.block_size)
            for block_id in range(len(self.block_owner))
        ]
        self._resident: Sequence[int] = []
        self._active: List[int] = []
        self._recency: Dict[int, float] = {}

    def snapshot_state(self) -> DistributedPlannerState:
        return DistributedPlannerState(
            resident=tuple(self._resident),
            active=tuple(self._active),
            recency=dict(self._recency),
        )

    def restore_state(self, state: DistributedPlannerState) -> None:
        self._resident = list(state.resident)
        self._active = list(state.active)
        self._recency = dict(state.recency)

    def preview(
        self,
        *,
        iteration: int,
        epoch: int,
        camera_ids: Sequence[int],
        camera_blocks: Mapping[int, Sequence[int]],
        share_residency: bool = False,
    ) -> Tuple[DistributedBatchPlan, DistributedPlannerState]:
        plan, recency = self._predict(
            iteration=iteration, epoch=epoch, camera_ids=camera_ids, camera_blocks=camera_blocks,
        )
        # Training owns the preview until commit. Checkpoint snapshots stay independent.
        resident = plan.global_resident_blocks
        return plan, DistributedPlannerState(
            resident=resident if share_residency and self.is_topc else tuple(resident),
            active=tuple(plan.global_active_blocks), recency=recency,
        )

    def _prepare_active_layout(
        self,
        *,
        camera_ids: Sequence[int],
        camera_blocks: Mapping[int, Sequence[int]],
    ) -> _ActiveLayout:
        global_camera_ids = [int(camera_id) for camera_id in camera_ids]
        if len(global_camera_ids) % self.world_size != 0:
            raise ValueError("Global camera count must be divisible by world_size")
        if len(set(global_camera_ids)) != len(global_camera_ids):
            raise ValueError("Distributed camera batches must contain unique camera IDs")

        def assign(
            camera_batch: Sequence[int],
            block_map: Mapping[int, Sequence[int]],
        ) -> List[List[int]]:
            camera_batch = list(camera_batch)
            if self.camera_assignment == "equal":
                local_count = len(camera_batch) // self.world_size
                return [
                    camera_batch[rank * local_count:(rank + 1) * local_count]
                    for rank in range(self.world_size)
                ]
            if self.camera_assignment == "gaussian_balanced":
                return assign_cameras_balanced(
                    camera_ids=camera_batch,
                    camera_blocks=block_map,
                    block_rows=self._block_rows,
                    world_size=self.world_size,
                )
            raise ValueError(f"Unsupported camera assignment: {self.camera_assignment}")

        rank_camera_ids = assign(global_camera_ids, camera_blocks)


        if self.camera_assignment == "equal":
            local_count = len(global_camera_ids) // self.world_size
            if any(len(values) != local_count for values in rank_camera_ids):
                raise RuntimeError("S1 camera assignment did not fill every rank")

        normalized_gradient_camera_blocks = {
            int(camera_id): sorted(
                {
                    int(block_id)
                    for block_id in camera_blocks.get(int(camera_id), [])
                    if 0 <= int(block_id) < len(self.block_owner)
                }
            )
            for camera_id in global_camera_ids
        }
        global_gradient_active = sorted(
            {
                block_id
                for blocks in normalized_gradient_camera_blocks.values()
                for block_id in blocks
            }
        )
        return _ActiveLayout(
            global_camera_ids=global_camera_ids,
            rank_camera_ids=rank_camera_ids,
            global_active=global_gradient_active,
            camera_blocks=normalized_gradient_camera_blocks,
        )

    def plan(
        self,
        *,
        iteration: int,
        epoch: int,
        camera_ids: Sequence[int],
        camera_blocks: Mapping[int, Sequence[int]],
    ) -> DistributedBatchPlan:
        plan, self._recency = self._predict(
            iteration=iteration, epoch=epoch, camera_ids=camera_ids, camera_blocks=camera_blocks,
        )
        self._active = list(plan.global_active_blocks)
        self._resident = plan.global_resident_blocks
        return plan

    def _predict(
        self, *, iteration: int, epoch: int, camera_ids: Sequence[int],
        camera_blocks: Mapping[int, Sequence[int]],
    ) -> Tuple[DistributedBatchPlan, Dict[int, float]]:
        layout = self._prepare_active_layout(
            camera_ids=camera_ids,
            camera_blocks=camera_blocks,
        )
        if self.resident_selection_policy == "passthrough_active_set":
            transition = compute_passthrough_resident_transition(
                current_active_blocks=self._active, next_active_blocks=layout.global_active,
                current_resident_blocks=self._resident, next_camera_ids=layout.global_camera_ids,
                next_camera_blocks=layout.camera_blocks, previous_recency_scores=self._recency,
                recency_decay=self.recency_decay,
            )
        else:
            transition = compute_topc_resident_transition(
                current_active_blocks=self._active,
                next_active_blocks=layout.global_active,
                current_resident_blocks=self._resident,
                next_camera_ids=layout.global_camera_ids,
                next_camera_blocks=layout.camera_blocks,
                previous_recency_scores=self._recency,
                lambda_weight=self.resident_lambda,
                recency_decay=self.recency_decay,
                resident_capacity_blocks=self.capacity,
                balanced_camera_seeds=self.balanced_camera_seeds,
                balanced_seed_fraction=self.balanced_seed_fraction,
                selection_only=True,
            )
        plan = self._build_plan(
            iteration=iteration,
            epoch=epoch,
            layout=layout,
            global_resident=transition.next_resident_blocks,
            stream_in_blocks=transition.stream_in_blocks,
            evict_blocks=transition.evict_blocks,
        )
        return plan, transition.updated_recency_scores or {}

    def refresh_active(
        self,
        *,
        predicted_plan: DistributedBatchPlan,
        predicted_state: DistributedPlannerState,
        camera_blocks: Optional[Mapping[int, Sequence[int]]],
    ) -> Tuple[Optional[DistributedBatchPlan], Optional[str]]:
        """Commit preview residency with the latest active rows, including coverage misses."""
        if (predicted_plan.global_resident_blocks is not predicted_state.resident
                and tuple(predicted_plan.global_resident_blocks) != tuple(predicted_state.resident)):
            raise ValueError("Preview plan and state have different resident blocks")
        if len(predicted_plan.rank_resident_blocks) != self.world_size:
            raise ValueError("Preview plan and planner have different world sizes")

        camera_ids = predicted_plan.global_camera_ids
        changes = {}
        if camera_blocks is None:
            active = predicted_plan.global_active_blocks
        elif self.camera_assignment == "gaussian_balanced":
            # Per-camera loads may change even if the visible union is unchanged.
            visible = set()
            changes["rank_camera_ids"] = assign_cameras_balanced(
                camera_ids=camera_ids, camera_blocks=camera_blocks,
                block_rows=self._block_rows, world_size=self.world_size,
                active_union=visible,
            )
            active = sorted(visible)
        else:
            active = sorted({
                int(block_id)
                for camera_id in camera_ids
                for block_id in camera_blocks.get(camera_id, ())
                if 0 <= int(block_id) < len(self.block_owner)
            })
        if not self.is_topc and active != predicted_plan.global_resident_blocks:
            return None, "fallback_uncapped_active_changed"
        if active != predicted_plan.global_active_blocks:
            # The preview's resident IDs are sorted. Probe only active IDs.
            resident = predicted_state.resident
            def covered(block_id):
                i = bisect_left(resident, block_id)
                return i < len(resident) and resident[i] == block_id

            changes.update(self._active_fields(active, covered))

        plan = replace(predicted_plan, **changes) if changes else predicted_plan
        self._resident = predicted_state.resident
        self._active = plan.global_active_blocks
        self._recency = predicted_state.recency
        return plan, None

    @property
    def is_topc(self) -> bool:
        return self.resident_selection_policy in ("topc_strict", "topc_balanced")

    def _active_fields(self, active, covered):
        groups = [[] for _ in range(self.world_size)]
        owner_rows = [0] * self.world_size
        count = 0
        for block_id in active:
            rank = self.block_owner[block_id]
            groups[rank].append(block_id)
            if covered(block_id):
                owner_rows[rank] += self._block_rows[block_id]
                count += 1
        return dict(
            global_active_blocks=active,
            rank_active_blocks=groups,
            global_gradient_active_blocks=active,
            rank_gradient_active_blocks=groups,
            rank_owner_active_rows=owner_rows,
            rank_participation_rows=[max(1, rows) for rows in owner_rows],
            active_resident_count=count,
        )

    def _build_plan(
        self,
        *,
        iteration: int,
        epoch: int,
        layout: _ActiveLayout,
        global_resident: List[int],
        stream_in_blocks: List[int],
        evict_blocks: List[int],
    ) -> DistributedBatchPlan:
        # The validated, static owner assigns every ID to exactly one rank.
        rank_resident_blocks = [[] for _ in range(self.world_size)]
        resident = set()
        for block_id in global_resident:
            if block_id in resident:
                raise RuntimeError("Duplicate resident block")
            resident.add(block_id)
            rank_resident_blocks[self.block_owner[block_id]].append(block_id)
        if not self.is_topc and resident != set(layout.global_active):
            raise RuntimeError("Uncapped residency must equal the complete active set")

        return DistributedBatchPlan(
            iteration=int(iteration), epoch=int(epoch),
            global_camera_ids=layout.global_camera_ids,
            rank_camera_ids=layout.rank_camera_ids,
            rank_resident_blocks=rank_resident_blocks,
            global_resident_blocks=global_resident,
            stream_in_blocks=stream_in_blocks,
            evict_blocks=evict_blocks,
            **self._active_fields(layout.global_active, resident.__contains__),
        )
