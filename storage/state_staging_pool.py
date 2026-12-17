"""Bounded lazy FP32 snapshot storage, independent of optimizer state locks.

Lock order: the producer may hold its state lock, but never waits for a lease
while holding this condition. GPU allocation, event queries and event waits
run outside the condition. Worker retirement never acquires a state lock.
"""
from dataclasses import dataclass
import threading
import time

import torch

MAX_SNAPSHOT_BLOCKS = 16


class StateStagingPoolError(RuntimeError):
    pass


@dataclass
class _Cell:
    tensor: object = None
    generation: int = 0
    state: str = "free"
    lease: object = None


@dataclass(frozen=True)
class TrustedStagingBatch:
    pool_id: int
    device: torch.device
    max_rows: int
    outputs: tuple
    row_counts: tuple
    storage_ptrs: frozenset
    control: object


@dataclass
class _Group:
    control: object
    remaining: int


@dataclass(eq=False)
class StagingLease:
    pool: object
    index: int
    generation: int
    tensor: object
    group: object
    retired: bool = False
    released: bool = False

    @property
    def control(self):
        if self.retired:
            raise ValueError("snapshot control belongs to a retired lease")
        return self.group.control

    def view(self, rows):
        rows = int(rows)
        if self.retired or not 1 <= rows <= self.pool.max_rows:
            raise ValueError("invalid or retired snapshot lease view")
        return self.tensor[:rows * 118]


class StateStagingPool:
    def __init__(self, device, max_rows, queue_capacity=32, batch_size=8, max_inflight=2,
                 *, allocator=None, control_factory=None):
        self.device, self.max_rows = torch.device(device), int(max_rows)
        if self.device.type == "cuda" and self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.batch_size, self.max_inflight = int(batch_size), int(max_inflight)
        self.queue_capacity = int(queue_capacity)
        if (not 1 <= self.max_rows <= 4096 or not 1 <= self.batch_size <= MAX_SNAPSHOT_BLOCKS
                or not 1 <= self.max_inflight <= 2 or self.queue_capacity < 0):
            raise ValueError("invalid state staging pool bounds")
        # One producer group, plus at most two eight-block encoder flights.
        self.capacity = self.queue_capacity + self.batch_size + min(8, self.batch_size) * self.max_inflight
        self.slot_bytes = self.max_rows * 118 * 4
        self.cv = threading.Condition()
        self._cells = [_Cell() for _ in range(self.capacity)]
        self._free = list(range(self.capacity - 1, -1, -1))
        self._controls = []
        self._pending = []
        self._quarantine_leases = {}
        self._failure = None
        self._closed = False
        self._live = self._peak = self._allocated = self._allocated_peak = 0
        self._quarantined = self._slabs = self._control_allocations = 0
        self._wait_ms = 0.0
        self._allocator = allocator or (lambda shape: torch.empty(shape, dtype=torch.float32, device=self.device))
        if control_factory is None:
            from .state_quantization_triton_batch import make_snapshot_control
            control_factory = lambda: make_snapshot_control(self.device)
        self._control_factory = control_factory

    def _check(self):
        if self._failure is not None:
            raise StateStagingPoolError("snapshot staging pool is poisoned") from self._failure

    def acquire_many(self, count):
        """Reserve the whole producer group and allocate missing storage outside the lock."""
        count = int(count)
        if not 1 <= count <= self.batch_size:
            raise ValueError("invalid snapshot lease count")
        waited = time.perf_counter()
        while True:
            self.collect()
            with self.cv:
                self._check()
                if self._closed:
                    raise StateStagingPoolError("snapshot staging pool is closed")
                if len(self._free) >= count:
                    self._wait_ms += (time.perf_counter() - waited) * 1000
                    indices = [self._free.pop() for _ in range(count)]
                    missing = [i for i in indices if self._cells[i].tensor is None]
                    control = self._controls.pop() if self._controls else None
                    for i in indices:
                        self._cells[i].state = "reserved"
                        self._cells[i].generation += 1
                    self._live += count
                    self._peak = max(self._peak, self._live)
                    break
                if not self._pending:
                    self.cv.wait()
                    continue
                lease, event = self._pending[0]
            # Deferred retirement must progress even without another collector.
            try:
                event.synchronize()
            except BaseException as error:
                self.quarantine(lease, error)
                raise StateStagingPoolError("snapshot staging acquire wait failed") from error
        try:
            slab = self._allocator((len(missing), self.max_rows * 118)) if missing else None
            if slab is not None and (slab.dtype != torch.float32 or slab.device != self.device
                    or tuple(slab.shape) != (len(missing), self.max_rows * 118) or not slab.is_contiguous()):
                raise ValueError("invalid snapshot slab allocation")
            fresh_control = control is None
            if fresh_control:
                control = self._control_factory()
                try:
                    if (control.host.shape != (MAX_SNAPSHOT_BLOCKS, 2) or control.host.dtype != torch.int32
                            or control.host.device.type != "cpu"
                            or (self.device.type == "cuda" and not control.host.is_pinned())
                            or control.gpu.shape != (MAX_SNAPSHOT_BLOCKS, 2) or control.gpu.dtype != torch.int32
                            or control.gpu.device != self.device or not control.gpu.is_contiguous()):
                        raise ValueError("invalid snapshot control workspace")
                except (AttributeError, ValueError):
                    control = None  # Invalid controls must never enter the reusable cache.
                    raise ValueError("invalid snapshot control workspace") from None
            with self.cv:
                self._check()
                if self._closed:
                    raise StateStagingPoolError("snapshot staging pool closed during allocation")
                if slab is not None:
                    for row, index in enumerate(missing):
                        self._cells[index].tensor = slab[row]
                    self._allocated += len(missing)
                    self._allocated_peak = max(self._allocated_peak, self._allocated)
                    self._slabs += 1
                self._control_allocations += int(fresh_control)
                group = _Group(control, count)
                leases = []
                for index in indices:
                    cell = self._cells[index]
                    cell.state = "leased"
                    cell.lease = StagingLease(self, index, cell.generation, cell.tensor, group)
                    leases.append(cell.lease)
                return leases
        except BaseException:
            with self.cv:
                for index in indices:
                    self._cells[index].state = "free"
                    self._free.append(index)
                if control is not None:
                    self._controls.append(control)
                self._live -= count
                self.cv.notify_all()
            raise

    def validate_leased_batch(self, leases, row_counts) -> TrustedStagingBatch:
        """Bind active pool-owned cells; shared slab storage is legal."""
        with self.cv:
            self._check()
            leases, rows = tuple(leases), tuple(map(int, row_counts))
            if not 1 <= len(leases) <= self.batch_size or len(rows) != len(leases):
                raise ValueError("invalid snapshot lease batch size")
            seen, outputs, group = set(), [], None
            for lease, count in zip(leases, rows):
                if (not isinstance(lease, StagingLease) or lease.pool is not self
                        or not isinstance(lease.index, int) or not 0 <= lease.index < self.capacity):
                    raise ValueError("invalid snapshot lease ownership")
                cell = self._cells[lease.index]
                if (lease.retired or lease.released or cell.lease is not lease
                        or cell.generation != lease.generation or cell.state != "leased"
                        or lease.tensor is not cell.tensor or lease.index in seen):
                    raise ValueError("forged, stale, retired or duplicate snapshot lease")
                if (not isinstance(lease.group, _Group) or lease.group.remaining <= 0
                        or (group is not None and lease.group is not group)):
                    raise ValueError("snapshot leases require one active control group")
                if not 1 <= count <= self.max_rows:
                    raise ValueError("invalid snapshot lease row count")
                group = lease.group
                seen.add(lease.index)
                outputs.append(cell.tensor[:count * 118])
            return TrustedStagingBatch(id(self), self.device, self.max_rows, tuple(outputs), rows,
                frozenset(out.untyped_storage().data_ptr() for out in outputs), group.control)

    def _cell_for(self, lease):
        if not isinstance(lease, StagingLease) or lease.pool is not self:
            raise ValueError("snapshot lease belongs to another pool")
        cell = self._cells[lease.index]
        if cell.generation != lease.generation:
            if lease.retired:
                return None
            raise ValueError("stale snapshot lease generation")
        return cell

    def _release(self, lease):
        cell = self._cell_for(lease)
        if cell is None or lease.released:
            return
        if cell.state not in {"leased", "retiring"}:
            raise ValueError("snapshot lease is not releasable")
        cell.state = "free"
        lease.retired = lease.released = True
        lease.tensor = None
        cell.lease = None
        self._free.append(lease.index)
        self._live -= 1
        lease.group.remaining -= 1
        if lease.group.remaining == 0:
            self._controls.append(lease.group.control)
        self.cv.notify_all()

    def retire(self, lease, *, completion_event=None, known_complete=False):
        """Return a proven-complete lease, or defer reuse until its event succeeds."""
        with self.cv:
            cell = self._cell_for(lease)
            if cell is None or lease.retired:
                return
            if known_complete:
                self._release(lease)
            elif completion_event is not None:
                lease.retired = True
                cell.state = "retiring"
                self._pending.append((lease, completion_event))
                self.cv.notify_all()
            else:
                raise ValueError("snapshot retirement needs a successful completion proof")

    def quarantine(self, lease, error):
        with self.cv:
            cell = self._cell_for(lease)
            if cell is None or lease.released or cell.state == "quarantined":
                return
            lease.retired = True
            cell.state = "quarantined"
            # Retain the control as well as GPU snapshot storage. Neither may
            # return to any allocator while completion remains unknown.
            self._quarantine_leases[lease.index] = lease
            self._quarantined += 1
            if self._failure is None:
                self._failure = error
            self.cv.notify_all()

    def collect(self):
        with self.cv:
            pending = list(self._pending)
        for lease, event in pending:
            try:
                ready = event.query()
            except BaseException as error:
                self.quarantine(lease, error)
                ready = False
            with self.cv:
                if (lease, event) not in self._pending:
                    continue
                cell = self._cell_for(lease)
                if cell is not None and cell.state == "quarantined":
                    self._pending.remove((lease, event))
                elif ready:
                    self._pending.remove((lease, event))
                    self._release(lease)
        with self.cv:
            self._check()

    def drain(self):
        while True:
            self.collect()
            with self.cv:
                self._check()
                if self._live == 0:
                    return
                events = [e for _, e in self._pending]
                if not events:
                    self.cv.wait()
                    continue
            try:
                events[0].synchronize()
            except BaseException as error:
                with self.cv:
                    leases = [l for l, e in self._pending if e is events[0]]
                for lease in leases:
                    self.quarantine(lease, error)
                raise StateStagingPoolError("snapshot staging drain failed") from error

    def close(self):
        with self.cv:
            self._closed = True
            self.cv.notify_all()
        self.drain()
        with self.cv:
            for cell in self._cells:
                cell.tensor = None
            self._controls.clear()
            self._allocated = 0

    def stats_snapshot(self):
        with self.cv:
            return dict(staging_capacity_blocks=self.capacity,
                staging_capacity_bytes=self.capacity * self.slot_bytes,
                staging_allocated_blocks=self._allocated, staging_allocated_bytes=self._allocated * self.slot_bytes,
                staging_allocated_peak_bytes=self._allocated_peak * self.slot_bytes,
                staging_live_blocks=self._live, staging_live_bytes=self._live * self.slot_bytes,
                staging_peak_blocks=self._peak, staging_peak_bytes=self._peak * self.slot_bytes,
                staging_quarantined_blocks=self._quarantined, staging_quarantined_bytes=self._quarantined * self.slot_bytes,
                staging_pending_retirements=len(self._pending), staging_slab_allocations=self._slabs,
                staging_control_allocations=self._control_allocations, staging_wait_ms=self._wait_ms,
                staging_closed=self._closed, staging_poisoned=self._failure is not None)
