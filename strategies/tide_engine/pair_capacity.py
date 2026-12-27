"""Deterministic projection-pair capacity helpers for distributed TideGS."""

from __future__ import annotations

INT32_PAIR_LIMIT = (1 << 31) - 1


def projection_pair_upper_bound(
    *, participation_rows: int, local_cameras: int, world_size: int
) -> int:
    """Return the packed projection upper bound used by gsplat's int32 path."""

    rows = int(participation_rows)
    cameras = int(local_cameras)
    world = int(world_size)
    if rows < 0 or cameras < 0 or world < 1:
        raise ValueError("participation_rows/local_cameras must be non-negative and world_size positive")
    return rows * cameras * world


def choose_safe_microbatch(
    *,
    local_camera_count: int,
    requested_microbatch: int,
    participation_rows: int,
    world_size: int,
    pair_capacity: int | None = None,
    policy: str = "eager_split",
) -> tuple[int | None, bool]:
    """Choose the largest valid divisor that fits the pair capacity.

    The returned boolean indicates that the requested value overflowed. ``None``
    means even a one-camera microbatch cannot satisfy the selected capacity.
    """

    local = int(local_camera_count)
    requested = int(requested_microbatch)
    rows = int(participation_rows)
    world = int(world_size)
    if local <= 0 or requested <= 0 or rows < 0 or world < 1:
        raise ValueError("camera counts and world_size must be positive")
    if requested > local or local % requested:
        raise ValueError("requested_microbatch must divide local_camera_count")
    mode = str(policy).lower()
    if mode not in {"eager_split", "error"}:
        raise ValueError("policy must be eager_split or error")
    capacity = INT32_PAIR_LIMIT if pair_capacity in (None, 0) else int(pair_capacity)
    if capacity <= 0:
        raise ValueError("pair_capacity must be positive when provided")
    # A configured buffer size can never raise the packed kernel's index limit.
    capacity = min(capacity, INT32_PAIR_LIMIT)
    requested_pairs = projection_pair_upper_bound(
        participation_rows=rows,
        local_cameras=requested,
        world_size=world,
    )
    if requested_pairs <= capacity:
        return requested, False
    if mode == "error":
        raise OverflowError(
            f"projection pair capacity exceeded: pairs={requested_pairs} capacity={capacity}"
        )
    max_cameras = capacity // max(1, rows * world)
    if max_cameras < 1:
        return None, True
    upper = min(requested, max_cameras)
    for candidate in range(upper, 0, -1):
        if local % candidate == 0:
            return candidate, True
    return None, True
