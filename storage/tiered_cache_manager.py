"""
Tiered Cache Manager with RAM buffering and LRU eviction.

Manages the CPU RAM layer between GPU and SSD:
- LRU cache for frequently accessed blocks
- Dirty tracking for modified blocks
- Asynchronous GPU->RAM sync
- Intelligent prefetching and eviction
"""

import threading
import time
from collections import OrderedDict
from contextlib import contextmanager
from itertools import chain
from queue import Queue, Empty, Full
from typing import Dict, List, Set, Optional, Tuple
import torch
from utils import scaling_diag as diag
import psutil
from utils.tide_trace import tide_range
try:
    from .state_quantization import StatePayload, state_payload_from_tensor
except ImportError:  # pragma: no cover - standalone lightweight test loader
    try:
        from storage.state_quantization import StatePayload, state_payload_from_tensor
    except ImportError:
        class StatePayload:  # type: ignore[no-redef]
            pass

        def state_payload_from_tensor(tensor, *, codec="fp32_v1", qtile_size=512):
            _ = codec, qtile_size
            return tensor


class _StateRead:
    """A single block's disk read. Access fields under state_payloads_lock."""

    __slots__ = ("version", "event", "done", "record", "users")

    def __init__(self, version):
        self.version = version
        self.event = None  # Most reads are uncontended.
        self.done = False
        self.record = None  # A completed cold start has no state extent.
        self.users = 1

    def wake(self):
        if self.event is not None:
            self.event.set()


class TieredCacheManager:
    """
    RAM Cache & Write Buffer for tiered storage system.

    Architecture:
    - cache_data: In-RAM copy of Gaussian blocks
    - dirty_set: Tracks blocks modified by GPU (needs flush to SSD)
    - lru_queue: Maintains access order for eviction
    - async_sync: Background thread for GPU->RAM transfers
    """

    def __init__(
        self,
        storage_manager,
        max_ram_gb: float = 16.0,
        block_size: int = 4096,
        point_dim: int = 59,
        prefetch_distance: int = 5,
        eviction_threshold: float = 0.8,
        verbose: bool = True,
        max_clean_state_cache_bytes: int = 256 * 1024 * 1024,
    ):
        """
        Initialize Tiered Cache Manager.

        Args:
            storage_manager: LogStorageManager instance
            max_ram_gb: Maximum RAM usage in GB
            block_size: Number of points per block
            point_dim: Dimension per point
            prefetch_distance: Number of future blocks to prefetch
            eviction_threshold: RAM usage ratio to trigger eviction (0-1)
            max_clean_state_cache_bytes: Byte cap for read-only SSD state records
        """

        # Keep a reference to the backing storage.
        # RAM-cache misses read from SSD through this object.
        # Dirty RAM-cache data is written to SSD through this object.
        self.storage = storage_manager
        self.max_ram_bytes = int(max_ram_gb * 1024 * 1024 * 1024)
        self.block_size = block_size
        self.point_dim = point_dim
        self.prefetch_distance = prefetch_distance
        self.eviction_threshold = eviction_threshold
        self.verbose = bool(verbose)

        # Bytes per block
        self.bytes_per_block = block_size * point_dim * 4  # float32

        # Cache storage
        # Core cache structure.
        # OrderedDict implements Least Recently Used (LRU).
        # - Move the most recently accessed entry to the end.
        # - Evict the first entry when the cache is full.
        self.cache_data: OrderedDict[int, torch.Tensor] = OrderedDict()
        self._cache_entry_bytes: Dict[int, int] = {}
        self._resident_ram_bytes = 0
        # Track dirty block IDs. An entry here is newer in RAM than on SSD.
        # Dirty blocks must be flushed to SSD before eviction.
        self.dirty_set: Set[int] = set()
        self.block_versions: Dict[int, int] = {}
        self.block_origin_iterations: Dict[int, int] = {}
        self.cache_lock = threading.RLock()
        
        # [FIX] Flushing buffer to prevent race condition
        # Keep dirty blocks being written to SSD here so prefetch cannot read stale data.
        # Key: block_id, value: (tensor, timestamp).
        self.flushing_buffer: Dict[int, Tuple[torch.Tensor, float, int]] = {}
        self.flushing_lock = threading.RLock()

        # Paired optimizer-state payloads kept with the Gaussian block until the
        # block is written back. Values are (opaque payload or FP32 tensor, step,
        # version).
        self.state_payloads: Dict[int, Tuple[object, int, int]] = {}
        self._state_payload_bytes = 0
        self.state_payloads_lock = threading.RLock()
        # SSD reads are clean: never mix them with pending paired writebacks.
        self.max_clean_state_cache_bytes = max(0, int(max_clean_state_cache_bytes))
        self._clean_state_read_cache: OrderedDict[int, Tuple[Dict, int]] = OrderedDict()
        self._clean_state_cache_bytes = 0
        # Only the affected block loses its read generation. The epoch remains
        # a diagnostic counter, never a fence for an entire batch.
        self._clean_state_cache_epoch = 0
        self._state_reads: Dict[int, _StateRead] = {}
        self._state_read_holds: Dict[int, int] = {}
        self._state_reads_closed = False
        self.state_prefetch_enabled = False
        self._state_flush_barrier = None
        self._state_pending_predicate = None
        # Distributed parameter publication and Adam snapshot submission can
        # finish in either order. Only the affected blocks are ineligible for LRU.
        self._pending_extent_versions: Dict[int, int] = {}
        self._snapshot_versions: Dict[int, int] = {}

        # Async sync queue: (block_id, gpu_tensor, cuda_stream)
        # Producer-consumer queue for asynchronously syncing GPU updates back to RAM.
        # Queue elements: (block_id, gpu_tensor, cuda_stream).
        # maxsize=100 prevents unbounded memory growth when the GPU runs ahead.
        self.sync_queue: Queue = Queue(maxsize=100)
        self.sync_thread = None
        self.sync_running = False

        # Async SSD writeback queue (dirty RAM -> SSD patch log)
        self.flush_queue: Queue = Queue(maxsize=128)
        self.flush_thread = None
        self.flush_running = False

        # Async SSD -> RAM future prefetch queue.  Urgent prefetch() remains
        # synchronous fallback; this queue warms Delta+ blocks off the main path.
        self.future_prefetch_queue: Queue = Queue(maxsize=64)
        self.future_prefetch_thread = None
        self.future_prefetch_running = False
        self.future_pending: Set[int] = set()
        self.future_lock = threading.RLock()

        # Per-block SSD read coordination.  The thread that creates an event
        # owns the SSD read; all other callers wait and reuse the cached result.
        self.inflight_reads: Dict[int, threading.Event] = {}
        self.inflight_lock = threading.RLock()

        # Prefetch tracking prevents duplicate requests for the same block.
        self.prefetch_history: Set[int] = set()
        self._foreground_iteration: Optional[int] = None
        self.timeline_enabled = False
        self._io_events: List[Dict[str, object]] = []
        self._io_events_lock = threading.Lock()

        # Optional listeners used by the single-card optimizer state tier.
        # They are deliberately additive: the Gaussian cache remains usable
        # when no optimizer is attached.
        self._state_eviction_listeners = []
        self._state_flush_complete_listeners = []
        self._state_admission_listeners = []

        # Statistics
        self.stats = {
            'cache_hits': 0,
            'cache_misses': 0,
            'evictions': 0,
            'flushes': 0,
            'prefetches': 0,
            'syncs': 0,
            'async_flush_requests': 0,
            'flush_queue_drops': 0,
            'async_flush_jobs': 0,
            'async_flush_blocks': 0,
            'async_flush_time': 0.0,
            'sync_flush_jobs': 0,
            'sync_flush_blocks': 0,
            'sync_flush_time': 0.0,
            'urgent_prefetch_calls': 0,
            'urgent_prefetch_blocks': 0,
            'urgent_prefetch_miss_blocks': 0,
            'urgent_prefetch_time': 0.0,
            'future_prefetch_submitted': 0,
            'future_prefetch_skipped': 0,
            'future_prefetch_dropped': 0,
            'future_prefetch_jobs': 0,
            'future_prefetch_blocks': 0,
            'future_prefetch_time': 0.0,
            'future_prefetch_errors': 0,
            'future_prefetch_reserved': 0,
            'urgent_storage_read_calls': 0,
            'urgent_storage_read_blocks': 0,
            'urgent_storage_read_time': 0.0,
            'future_storage_read_calls': 0,
            'future_storage_read_blocks': 0,
            'future_storage_read_time': 0.0,
            'future_materialize_time': 0.0,
            'ssd_bytes_read_urgent': 0,
            'ssd_bytes_read_future': 0,
            'ssd_bytes_written_async': 0,
            'ssd_bytes_written_sync': 0,
            'ssd_state_bytes_written_async': 0,
            'ssd_state_bytes_written_sync': 0,
            'inflight_wait_blocks': 0,
            'inflight_wait_time': 0.0,
            'inflight_fallback_blocks': 0,
            'state_read_joined_blocks': 0,
            'state_read_retry_blocks': 0,
            'state_read_cache_hits': 0,
            'state_read_storage_blocks': 0,
        }

        # Start async worker threads before any cache operation or listener
        # notification.  State listeners are optional and must not control
        # the lifetime of the Gaussian cache workers.
        self._start_sync_thread()
        self._start_flush_thread()
        self._start_future_prefetch_thread()

    def _check_storage_health(self):
        check = getattr(self.storage, "assert_healthy", None)
        if callable(check):
            check()

    def register_state_eviction_listener(self, callback) -> None:
        """Notify a listener when a clean Gaussian block leaves RAM."""
        if not callable(callback):
            raise TypeError("state eviction listener must be callable")
        with self.cache_lock:
            if callback not in self._state_eviction_listeners:
                self._state_eviction_listeners.append(callback)

    def register_state_flush_complete_listener(self, callback) -> None:
        """Notify a listener after a dirty Gaussian eviction leaves flushing."""
        if not callable(callback):
            raise TypeError("state flush-complete listener must be callable")
        with self.cache_lock:
            if callback not in self._state_flush_complete_listeners:
                self._state_flush_complete_listeners.append(callback)

    def register_state_admission_listener(self, callback) -> None:
        """Notify a listener when a Gaussian block is present in RAM."""
        if not callable(callback):
            raise TypeError("state admission listener must be callable")
        with self.cache_lock:
            if callback not in self._state_admission_listeners:
                self._state_admission_listeners.append(callback)

    def begin_extent_writeback(self, versions: Dict[int, int]) -> None:
        """Reserve the GPU versions before the asynchronous parameter handoff."""
        with self.cache_lock:
            if self._snapshot_versions or not self._pending_extent_versions.keys().isdisjoint(versions):
                raise RuntimeError("overlapping parameter/state writeback")
            self._snapshot_versions = dict(versions)
            self._pending_extent_versions.update(versions)

    def cancel_extent_writeback(self) -> None:
        """Undo a failed submission before the foreground starts snapshotting."""
        with self.cache_lock:
            for block in self._snapshot_versions:
                self._pending_extent_versions.pop(block, None)
            self._snapshot_versions = {}

    def finish_extent_snapshots(self) -> None:
        """Encoding may continue under the existing per-block flush barrier."""
        with self.cache_lock:
            for block, version in self._snapshot_versions.items():
                if self.block_versions.get(block, 0) >= version:
                    self._pending_extent_versions.pop(block, None)
            self._snapshot_versions = {}

    def extent_snapshot_versions(self, block_ids):
        # The single foreground producer owns this immutable map from begin
        # through finish. Never take cache_lock while holding optimizer locks.
        current = self._snapshot_versions
        return [current[b] if b in current else int(self.block_versions.get(b, 0))
                for b in block_ids]

    def register_state_flush_barrier(self, callback) -> None:
        """Wait for a listener before a patch write that may carry state.

        Paired optimizer state is attached by a background encode worker; the
        barrier keeps a flush from writing a block while its state is still in
        flight, which would persist parameters without their moment tensors.
        """
        if not callable(callback):
            raise TypeError("state flush barrier must be callable")
        self._state_flush_barrier = callback

    def register_state_pending_predicate(self, callback) -> None:
        """Tell the cache which blocks still have an in-flight state encode.

        Such a block must be written back rather than dropped as a clean
        victim: its state payload is attached by the encode worker, and losing
        the block now would leave the pair only half persisted.
        """
        if not callable(callback):
            raise TypeError("state pending predicate must be callable")
        self._state_pending_predicate = callback

    def _notify_state_listeners(self, listeners, block_id: int, version: int = 0) -> None:
        for callback in tuple(listeners):
            try:
                callback(int(block_id), int(version))
            except Exception as error:
                print(
                    f"[TieredCache] WARNING: state listener failed for block "
                    f"{int(block_id)}: {error}"
                )

    def enable_state_prefetch(self, enabled: bool = True) -> None:
        """Prefetch paired state extents together with future Gaussian blocks."""
        self.state_prefetch_enabled = bool(enabled)

    def _prefetch_states_for(self, block_ids) -> None:
        if not self.state_prefetch_enabled:
            return
        if not hasattr(self.storage, "read_block_states"):
            return
        try:
            payloads = self.state_prefetch(block_ids)
        except Exception as error:
            print(f"[TieredCache] WARNING: state prefetch failed: {error}")
            return
        self.stats['state_prefetch_blocks'] = (
            self.stats.get('state_prefetch_blocks', 0) + len(payloads)
        )

    def _invalidate_clean_state_locked(self, block_id: int) -> None:
        """Invalidate a read generation; caller holds state_payloads_lock."""
        self._clean_state_cache_epoch += 1
        flight = self._state_reads.pop(int(block_id), None)
        if flight is not None:
            flight.wake()
        entry = self._clean_state_read_cache.pop(int(block_id), None)
        if entry is not None:
            self._clean_state_cache_bytes -= entry[1]

    def _cache_clean_state_locked(self, block_id: int, record: Dict) -> None:
        # Count both representations when legacy records retain bytes and a
        # tensor, but count aliases of the same backing storage only once.
        tensors = [value for value in record.values() if torch.is_tensor(value)]
        buffers = {}
        for value in record.values():
            if isinstance(value, StatePayload):
                value = value.payload
            if isinstance(value, (bytes, bytearray, memoryview)):
                buffers[id(value)] = memoryview(value).nbytes
        size = self._unique_storage_bytes(tensors) + sum(buffers.values())
        old = self._clean_state_read_cache.pop(block_id, None)
        if old is not None:
            self._clean_state_cache_bytes -= old[1]
        cap = max(0, int(self.max_clean_state_cache_bytes))
        # Oversized reads remain usable by the caller without displacing the
        # entire cache or violating the byte limit.
        if cap and size <= cap:
            self._clean_state_read_cache[block_id] = (dict(record), size)
            self._clean_state_cache_bytes += size
        while self._clean_state_read_cache and self._clean_state_cache_bytes > cap:
            _, (_, evicted_bytes) = self._clean_state_read_cache.popitem(last=False)
            self._clean_state_cache_bytes -= evicted_bytes

    @staticmethod
    def _state_payload_size(payload) -> int:
        if isinstance(payload, StatePayload):
            return int(payload.compressed_size)
        return int(payload.numel()) * int(payload.element_size())

    def _pop_state_payload_locked(self, block_id: int):
        """Remove pending state and its byte charge under state_payloads_lock."""
        entry = self.state_payloads.pop(block_id, None)
        if entry is not None:
            self._state_payload_bytes -= self._state_payload_size(entry[0])
        return entry

    def state_payload_stats(self) -> Tuple[int, int]:
        """Return pending state count and bytes without walking the payloads."""
        with self.state_payloads_lock:
            return len(self.state_payloads), self._state_payload_bytes

    def attach_block_state(
        self,
        block_id: int,
        payload,
        *,
        step: int = 0,
        state_version: Optional[int] = None,
    ) -> None:
        """Attach a flat optimizer-state payload to a cached Gaussian block.

        The payload is written to the same patch as the block on the next flush,
        so state and parameters share one index version.
        """
        if payload is None:
            with self.state_payloads_lock:
                self._invalidate_clean_state_locked(block_id)
            return
        if isinstance(payload, StatePayload):
            cached_value = payload
        elif torch.is_tensor(payload):
            cached_value = payload.detach().to("cpu").contiguous()
        else:
            cached_value = torch.as_tensor(payload, dtype=torch.float32).contiguous()
        payload_bytes = self._state_payload_size(cached_value)
        with self.state_payloads_lock:
            self._invalidate_clean_state_locked(block_id)
            version = (
                int(state_version)
                if state_version is not None
                else int(self.block_versions.get(int(block_id), 0))
            )
            entry = (cached_value, int(step), version)
            old = self.state_payloads.get(int(block_id))
            old_bytes = 0 if old is None else self._state_payload_size(old[0])
            self.state_payloads[int(block_id)] = entry
            self._state_payload_bytes += payload_bytes - old_bytes

    def take_block_state(self, block_id: int):
        """Remove and return the attached state payload for a block, if any."""
        self._check_storage_health()
        with self.state_payloads_lock:
            self._invalidate_clean_state_locked(block_id)
            entry = self._pop_state_payload_locked(int(block_id))
        if entry is None:
            return None
        state_value, step, version = entry
        result = {"payload": state_value, "step": int(step), "version": int(version)}
        if torch.is_tensor(state_value):
            result["tensor"] = state_value
        return result

    def peek_block_state(self, block_id: int):
        self._check_storage_health()
        with self.state_payloads_lock:
            entry = self.state_payloads.get(int(block_id))
        if entry is None:
            return None
        state_value, step, version = entry
        result = {"payload": state_value, "step": int(step), "version": int(version)}
        if torch.is_tensor(state_value):
            result["tensor"] = state_value
        return result

    def take_block_state_if_match(self, block_id: int, *, payload, step: int, version: int):
        """Consume the exact restored generation, preserving newer attachments."""
        with self.state_payloads_lock:
            self._invalidate_clean_state_locked(block_id)
            entry = self.state_payloads.get(int(block_id))
            if (entry is None or entry[0] is not payload
                    or int(entry[1]) != int(step) or int(entry[2]) != int(version)):
                return None
            self._pop_state_payload_locked(int(block_id))
        return {"payload": entry[0], "step": int(entry[1]), "version": int(entry[2])}

    def peek_block_states(self, block_ids) -> Dict[int, Dict]:
        """Snapshot all requested pending states under a single lock."""
        self._check_storage_health()
        block_ids = list(dict.fromkeys(int(block_id) for block_id in block_ids))
        result: Dict[int, Dict] = {}
        with self.state_payloads_lock:
            for block_id in block_ids:
                entry = self.state_payloads.get(block_id)
                if entry is None:
                    continue
                state_value, step, version = entry
                record = {"payload": state_value, "step": int(step), "version": int(version)}
                if torch.is_tensor(state_value):
                    record["tensor"] = state_value
                result[block_id] = record
        return result

    def consume_block_states_if_match(self, expected_records: Dict[int, Dict]) -> None:
        """Atomically consume restored generations, preserving newer state."""
        expected_records = [(int(block_id), record) for block_id, record in expected_records.items()]
        with self.state_payloads_lock:
            for block_id, expected in expected_records:
                entry = self.state_payloads.get(block_id)
                if entry is None:
                    continue
                error_message = f"optimizer state changed during consume for block {block_id}"
                try:
                    matches = (
                        entry[0] is expected["payload"]
                        and int(entry[1]) == int(expected["step"])
                        and int(entry[2]) == int(expected["version"])
                    )
                except (KeyError, TypeError, ValueError, OverflowError) as error:
                    raise RuntimeError(error_message) from error
                if not matches:
                    raise RuntimeError(error_message)
            for block_id, _ in expected_records:
                self._pop_state_payload_locked(block_id)
                self._invalidate_clean_state_locked(block_id)

    @contextmanager
    def hold_state_reads(self, block_ids=None):
        """Keep the active upload batch reusable across the CPU -> GPU handoff.

        This is a lifetime extension only. Queued work never reserves a read.
        Demand borrows the worker's small live batch until it has claimed bytes.
        """
        with self.state_payloads_lock:
            ids = tuple(self._state_read_holds if block_ids is None else block_ids)
            for block in ids:
                self._state_read_holds[block] = self._state_read_holds.get(block, 0) + 1
        try:
            yield
        finally:
            with self.state_payloads_lock:
                for block in ids:
                    self._state_read_holds[block] -= 1
                    if not self._state_read_holds[block]:
                        del self._state_read_holds[block]
                        read = self._state_reads.get(block)
                        if read is not None and not read.users:
                            del self._state_reads[block]

    def state_disk_versions(self, blocks):
        """Use the committed extent version, not an in-progress Gaussian writeback."""
        getter = getattr(self.storage, "get_block_versions", None)
        return getter(blocks) if callable(getter) else {}

    def _reserve_state_reads(self, blocks, versions, result, owned, joined, allow_storage):
        retry = []
        with self.state_payloads_lock:
            if self._state_reads_closed:
                raise RuntimeError("state cache is shut down")
            for block in blocks:
                if block in self.state_payloads:
                    result[block] = self.peek_block_state(block)
                    continue
                version = versions.get(block)
                clean = self._clean_state_read_cache.get(block)
                read = self._state_reads.get(block)
                # Our index snapshot may predate a newer caller taking the
                # cache lock. Never evict its entry or cancel its read.
                newest = read.version if read else clean[0].get("version") if clean else None
                if version is not None and newest is not None and newest > version:
                    retry.append(block)
                    continue
                if ((clean and version is not None and clean[0].get("version") != version)
                        or (read is not None and read.version != version)):
                    self._invalidate_clean_state_locked(block)
                    clean = read = None
                if clean:
                    self._clean_state_read_cache.move_to_end(block)
                    result[block] = dict(clean[0])
                    self.stats['state_read_cache_hits'] += 1
                    if block in self._state_read_holds and read is None:
                        read = self._state_reads[block] = _StateRead(version)
                        read.done, read.record, read.users = True, clean[0], 0
                elif read is not None and read.done:
                    if read.record is not None:
                        result[block] = dict(read.record)
                    self.stats['state_read_joined_blocks'] += 1
                elif allow_storage:
                    if read is None:
                        owned[block] = self._state_reads[block] = _StateRead(version)
                    else:
                        if read.event is None:
                            read.event = threading.Event()
                        read.users += 1
                        joined[block] = read
                        self.stats['state_read_joined_blocks'] += 1
        return retry

    def _publish_state_reads(self, owned, records, versions):
        with self.state_payloads_lock:
            self.stats['state_read_storage_blocks'] += len(records)
            for block, read in owned.items():
                record = records.get(block)
                if self._state_reads.get(block) is not read:
                    continue
                # A writer may have committed just before we took the file
                # read lock. Accept the latest version actually read, once.
                version = versions.get(block)
                loaded = record.get("version") if record is not None else read.version
                if version is not None and loaded != version:
                    del self._state_reads[block]
                else:
                    read.version = version
                    if record is not None:
                        self._cache_clean_state_locked(block, record)
                        read.record = record
                    read.done = True
                read.wake()

    def _release_state_reads(self, reads, *, owner):
        with self.state_payloads_lock:
            for block, read in reads.items():
                read.users -= 1
                if self._state_reads.get(block) is not read:
                    continue
                if owner and not read.done:
                    # The storage call or publication failed. Never leave a
                    # waiter parked on a failed owner, even for partial batches.
                    del self._state_reads[block]
                    read.wake()
                elif not read.users and block not in self._state_read_holds:
                    del self._state_reads[block]

    def state_prefetch(self, block_ids, *, allow_storage: bool = True) -> Dict[int, Dict]:
        """Resolve pending, clean, and shared disk reads for both state codecs."""
        self._check_storage_health()
        pending = list(dict.fromkeys(int(b) for b in block_ids))
        result: Dict[int, Dict] = {}
        allow_storage = allow_storage and hasattr(self.storage, "read_block_states")
        for _ in range(3):
            if not pending:
                return result
            versions = self.state_disk_versions(pending)
            owned, joined = {}, {}
            try:
                retry = self._reserve_state_reads(pending, versions, result, owned, joined, allow_storage)
                if not owned and not joined and not retry:
                    return result
                # Publish our whole disjoint subset before waiting on anybody
                # else. Never wait with a cache lock or file lock.
                records = {}
                if owned:
                    missing = list(owned)
                    records = self.storage.read_block_states(missing)
                    versions = self.state_disk_versions(missing)
                    self._publish_state_reads(owned, records, versions)
                for read in joined.values():
                    read.event.wait()
                if joined:
                    self._check_storage_health()
                    versions = self.state_disk_versions(pending)
                with self.state_payloads_lock:
                    if self._state_reads_closed:
                        raise RuntimeError("state cache is shut down")
                    for block, read in chain(owned.items(), joined.items()):
                        if block in self.state_payloads:
                            result[block] = self.peek_block_state(block)
                        elif (read.done and self._state_reads.get(block) is read
                              and versions.get(block) == read.version):
                            if read.record is not None:
                                result[block] = dict(read.record)
                        elif (block in owned and block not in self._state_reads
                              and versions.get(block) == read.version and
                              (read.version is None or block not in records
                               or records[block].get("version") == read.version)):
                            # A same-version eviction/consume must not trigger
                            # re-insertion. Only the original reader may finish
                            # with its snapshot, never a detached waiter.
                            if block in records:
                                result[block] = dict(records[block])
                        else:
                            retry.append(block)
                    self.stats['state_read_retry_blocks'] += len(retry)
                pending = retry
            finally:
                if owned:
                    self._release_state_reads(owned, owner=True)
                if joined:
                    self._release_state_reads(joined, owner=False)
        if pending:
            raise RuntimeError(f"state reads kept changing for blocks {pending[:8]}")
        return result

    def _state_payloads_for_flush(self, block_ids, block_versions) -> Dict[int, Tuple[object, int]]:
        payloads: Dict[int, Tuple[object, int]] = {}
        with self.state_payloads_lock:
            for block_id in block_ids:
                self._invalidate_clean_state_locked(block_id)
                entry = self.state_payloads.get(int(block_id))
                if entry is None:
                    continue
                state_value, step, version = entry
                flush_version = block_versions.get(int(block_id))
                if flush_version is None or int(version) <= int(flush_version):
                    payloads[int(block_id)] = (state_value, int(step))
        return payloads

    def _forget_flushed_states(self, block_ids, block_versions) -> None:
        with self.state_payloads_lock:
            for block_id in block_ids:
                self._invalidate_clean_state_locked(block_id)
                entry = self.state_payloads.get(int(block_id))
                if entry is None:
                    continue
                _, _, version = entry
                flush_version = block_versions.get(int(block_id))
                if flush_version is not None and int(version) <= int(flush_version):
                    self._pop_state_payload_locked(int(block_id))

    def set_foreground_iteration(self, iteration: Optional[int]) -> None:
        self._foreground_iteration = (
            None if iteration is None else int(iteration)
        )

    def set_timeline_enabled(self, enabled: bool) -> None:
        """Enable precise host-clock events for an explicit profiling run."""
        self.timeline_enabled = bool(enabled)

    def _record_io_event(self, **event) -> None:
        if self.timeline_enabled:
            event.setdefault("thread_id", threading.get_native_id())
            event.setdefault("timing_source", "host_monotonic")
        with self._io_events_lock:
            self._io_events.append(dict(event))

    def record_io_event(self, **event) -> None:
        self._record_io_event(**event)

    def record_partitioned_io_events(
        self,
        *,
        operation: str,
        tier: str,
        block_tensors: Dict[int, torch.Tensor],
        service_ms: float,
        block_origin_iterations: Optional[Dict[int, int]] = None,
        origin_iteration: Optional[int] = None,
    ) -> None:
        if not block_tensors:
            return
        groups: Dict[Optional[int], Dict[str, int]] = {}
        for raw_block_id, tensor in block_tensors.items():
            block_id = int(raw_block_id)
            origin = None
            if block_origin_iterations is not None:
                origin = block_origin_iterations.get(block_id)
            if origin is None:
                origin = origin_iteration
            if origin is not None:
                origin = int(origin)
            values = groups.setdefault(origin, {"blocks": 0, "bytes": 0})
            values["blocks"] += 1
            values["bytes"] += self._tensor_nbytes(tensor)

        total_bytes = sum(values["bytes"] for values in groups.values())
        total_blocks = sum(values["blocks"] for values in groups.values())
        for origin, values in groups.items():
            weight = (
                float(values["bytes"]) / float(total_bytes)
                if total_bytes > 0
                else float(values["blocks"]) / float(total_blocks)
            )
            self._record_io_event(
                operation=operation,
                tier=tier,
                origin_iteration=origin,
                target_iteration=None,
                blocks=values["blocks"],
                bytes=values["bytes"],
                service_ms=float(service_ms) * weight,
            )

    def drain_io_events(self) -> List[Dict[str, object]]:
        with self._io_events_lock:
            events = list(self._io_events)
            self._io_events.clear()
        return events

    def _start_sync_thread(self):
        """Start background thread for async GPU->RAM sync."""
        # Start a background thread for asynchronous GPU-to-CPU synchronization.
        self.sync_running = True
        self.sync_thread = threading.Thread(target=self._sync_worker, daemon=True) # The daemon thread exits with the main process.
        self.sync_thread.start()
        self._log("[TieredCache] Async sync thread started")

    def _start_flush_thread(self):
        """Start background thread for async RAM->SSD dirty writeback."""
        self.flush_running = True
        self.flush_thread = threading.Thread(target=self._flush_worker, daemon=True)
        self.flush_thread.start()
        self._log("[TieredCache] Async flush thread started")

    def _start_future_prefetch_thread(self):
        """Start background thread for SSD->RAM future prefetch."""
        self.future_prefetch_running = True
        self.future_prefetch_thread = threading.Thread(
            target=self._future_prefetch_worker,
            daemon=True,
        )
        self.future_prefetch_thread.start()
        self._log("[TieredCache] Async future prefetch thread started")

    def _log(self, message: str) -> None:
        if self.verbose:
            print(message)

    @staticmethod
    def _tensor_nbytes(tensor: torch.Tensor) -> int:
        element_size = getattr(tensor, 'element_size', None)
        bytes_per_element = int(element_size()) if callable(element_size) else 4
        return int(tensor.numel()) * bytes_per_element

    @classmethod
    def _unique_storage_bytes(cls, tensors) -> int:
        storages = {}
        for tensor in tensors:
            if tensor is None:
                continue
            try:
                storage = tensor.untyped_storage()
                key = (
                    str(tensor.device),
                    int(storage.data_ptr()),
                    int(storage.nbytes()),
                )
                storages[key] = int(storage.nbytes())
            except (AttributeError, RuntimeError):
                storages[("tensor", id(tensor))] = cls._tensor_nbytes(tensor)
        return sum(storages.values())

    @staticmethod
    def _clone_cache_block(tensor: torch.Tensor) -> torch.Tensor:
        """Keep cache copies pageable. Only transfer slots need pinned storage."""
        if not hasattr(tensor, 'device'):
            return tensor.clone()
        if tensor.device.type != 'cpu':
            raise ValueError(
                f"RAM cache requires CPU tensors, got device={tensor.device}"
            )
        alloc = diag.start() if diag.active and diag.sampled() else 0
        owned = torch.empty(tuple(tensor.shape), dtype=tensor.dtype, device='cpu')
        if alloc:
            diag.end("cache.alloc_cpu_sample", alloc, size=owned.nbytes, span=True)
            clone = diag.start()
        owned.copy_(tensor)
        if alloc:
            diag.end("cache.clone_sample", clone, size=owned.nbytes)
        return owned

    def _store_cache_block_locked(
        self,
        block_id: int,
        tensor: torch.Tensor,
    ) -> None:
        block_id = int(block_id)
        self._resident_ram_bytes -= self._cache_entry_bytes.get(block_id, 0)
        block_bytes = self._tensor_nbytes(tensor)
        self.cache_data[block_id] = tensor
        self.cache_data.move_to_end(block_id)
        self._cache_entry_bytes[block_id] = block_bytes
        self._resident_ram_bytes += block_bytes
        if self._state_admission_listeners:
            self._notify_state_listeners(
                self._state_admission_listeners,
                block_id,
                int(self.block_versions.get(block_id, 0)),
            )

    def _pop_lru_cache_block_locked(self) -> Tuple[int, torch.Tensor]:
        block_id, tensor = self.cache_data.popitem(last=False)
        with self.state_payloads_lock:
            self._invalidate_clean_state_locked(block_id)
        self._resident_ram_bytes -= self._cache_entry_bytes.pop(block_id, 0)
        return block_id, tensor

    def _lookup_cached_or_flushing(
        self,
        block_id: int,
        promote_flushing: bool = False,
    ) -> Tuple[Optional[torch.Tensor], Optional[str]]:
        """Return a RAM-resident block without touching SSD."""
        self._check_storage_health()
        lock = (diag.lock(self.cache_lock, "cache.lookup_sample")
                if diag.active and diag.sampled() else self.cache_lock)
        with lock:
            tensor = self.cache_data.get(block_id)
            if tensor is not None:
                self.cache_data.move_to_end(block_id)
                return tensor, 'cache'

            with self.flushing_lock:
                flushing_entry = self.flushing_buffer.get(block_id)
                if flushing_entry is None:
                    return None, None
                tensor, _, flushing_version = flushing_entry
                if promote_flushing:
                    cached_tensor = self.cache_data.get(block_id)
                    if cached_tensor is not None:
                        self.cache_data.move_to_end(block_id)
                        return cached_tensor, 'cache'
                    self._store_cache_block_locked(block_id, tensor)
                    self.block_versions[block_id] = max(
                        self.block_versions.get(block_id, 0),
                        int(flushing_version),
                    )
                return tensor, 'flushing'

    def _publish_storage_block(
        self,
        block_id: int,
        tensor: torch.Tensor,
        loaded_version: int,
        *,
        promote_flushing: bool,
    ) -> Tuple[Optional[torch.Tensor], bool, bool]:
        """Publish one SSD result without replacing a newer RAM-known version."""
        block_id = int(block_id)
        loaded_version = int(loaded_version)
        with self.cache_lock:
            with self.flushing_lock:
                known_version = int(self.block_versions.get(block_id, -1))
                cached_tensor = self.cache_data.get(block_id)
                flushing_entry = self.flushing_buffer.get(block_id)

                if flushing_entry is not None:
                    flushing_tensor, _, flushing_version = flushing_entry
                    flushing_version = int(flushing_version)
                    if (
                        flushing_version >= loaded_version
                        and flushing_version >= known_version
                    ):
                        if promote_flushing and cached_tensor is None:
                            self._store_cache_block_locked(
                                block_id,
                                flushing_tensor,
                            )
                        self.block_versions[block_id] = max(
                            known_version,
                            flushing_version,
                        )
                        return flushing_tensor, False, False

                if cached_tensor is not None and known_version >= loaded_version:
                    self.cache_data.move_to_end(block_id)
                    return cached_tensor, False, False

                if known_version > loaded_version:
                    return None, False, True

                self._store_cache_block_locked(block_id, tensor)
                self.block_versions[block_id] = loaded_version
                return tensor, True, False

    def _read_current_storage_blocks(
        self,
        block_ids: List[int],
        *,
        promote_flushing: bool,
        max_attempts: int = 3,
        diag_origin=None, diag_target=None,
    ):
        """Read and version-arbitrate SSD blocks, retrying stale completions."""
        pending = sorted(set(int(block_id) for block_id in block_ids))
        resolved: Dict[int, torch.Tensor] = {}
        inserted = 0
        physical_blocks = 0
        physical_bytes = 0
        read_elapsed = 0.0
        materialize_elapsed = 0.0
        read_start_ns = None
        read_end_ns = None
        read_attempts = 0

        for _ in range(max_attempts):
            if not pending:
                break
            attempt_start_ns = (
                time.perf_counter_ns() if self.timeline_enabled else None
            )
            storage_call = diag.start()
            read_start = time.perf_counter()
            with tide_range("tide.io.ssd.read.service"):
                loaded, loaded_versions = self._read_storage_blocks(pending)
            storage_end = diag.start()
            read_elapsed += time.perf_counter() - read_start
            read_attempts += 1
            if attempt_start_ns is not None:
                if read_start_ns is None:
                    read_start_ns = attempt_start_ns
                read_end_ns = time.perf_counter_ns()
            physical_blocks += len(loaded)
            attempt_bytes = sum(
                self._tensor_nbytes(tensor) for tensor in loaded.values()
            )
            physical_bytes += attempt_bytes
            if storage_call:
                diag.active.add("cache.storage_read", storage_call, storage_end, size=attempt_bytes,
                                items=len(loaded), origin=diag_origin, target=diag_target, span=True)

            retry = []
            publish = diag.start()
            materialize_start = time.perf_counter()
            for block_id in pending:
                tensor = loaded.get(block_id)
                if tensor is None:
                    retry.append(block_id)
                    continue
                selected, was_inserted, stale = self._publish_storage_block(
                    block_id,
                    tensor,
                    int(loaded_versions.get(block_id, 0)),
                    promote_flushing=promote_flushing,
                )
                if stale or selected is None:
                    retry.append(block_id)
                    continue
                resolved[block_id] = selected
                inserted += int(was_inserted)
            materialize_elapsed += time.perf_counter() - materialize_start
            diag.end("cache.publish", publish, items=len(loaded), size=attempt_bytes,
                     origin=diag_origin, target=diag_target, span=True)
            pending = retry

        if pending:
            known_versions = {
                block_id: int(self.block_versions.get(block_id, -1))
                for block_id in pending
            }
            storage_versions = self._storage_versions(pending)
            raise RuntimeError(
                "SSD read could not catch the latest RAM-known block versions: "
                f"blocks={pending[:8]} known={known_versions} "
                f"storage={storage_versions}"
            )

        return {
            "blocks": resolved,
            "inserted": inserted,
            "physical_blocks": physical_blocks,
            "physical_bytes": physical_bytes,
            "read_elapsed": read_elapsed,
            "materialize_elapsed": materialize_elapsed,
            "read_start_ns": read_start_ns,
            "read_end_ns": read_end_ns,
            "read_attempts": read_attempts,
        }

    def _storage_versions(self, block_ids: List[int]) -> Dict[int, int]:
        getter = getattr(self.storage, "get_block_versions", None)
        if not callable(getter):
            return {int(block_id): 0 for block_id in block_ids}
        return {
            int(block_id): int(version)
            for block_id, version in getter(block_ids).items()
        }

    def _read_storage_blocks(
        self,
        block_ids: List[int],
    ) -> Tuple[Dict[int, torch.Tensor], Dict[int, int]]:
        reader = getattr(self.storage, "read_blocks_with_versions", None)
        if callable(reader):
            blocks, versions = reader(block_ids)
            return blocks, {
                int(block_id): int(version)
                for block_id, version in versions.items()
            }
        blocks = self.storage.read_blocks(block_ids)
        return blocks, self._storage_versions(list(blocks))

    def get_block_versions(self, block_ids: List[int]) -> Dict[int, int]:
        self._check_storage_health()
        storage_missing = []
        versions = {}
        with self.cache_lock:
            for raw_block_id in block_ids:
                block_id = int(raw_block_id)
                if block_id in self.block_versions:
                    versions[block_id] = int(self.block_versions[block_id])
                else:
                    storage_missing.append(block_id)
        if storage_missing:
            versions.update(self._storage_versions(storage_missing))
        return versions

    def _reserve_inflight_read(self, block_id: int) -> Tuple[threading.Event, bool]:
        """Reserve the right to read one block from SSD."""
        with self.inflight_lock:
            event = self.inflight_reads.get(block_id)
            if event is not None:
                return event, False

            event = threading.Event()
            self.inflight_reads[block_id] = event
            return event, True

    def _complete_inflight_reads(self, block_ids: List[int]) -> None:
        """Wake waiters for completed, skipped, or failed SSD reads."""
        events = []
        with self.inflight_lock:
            for block_id in block_ids:
                event = self.inflight_reads.pop(int(block_id), None)
                if event is not None:
                    events.append(event)

        for event in events:
            event.set()

    def _wait_for_inflight_read(self, event: threading.Event) -> None:
        waiting = diag.start()
        t0 = time.time()
        with tide_range("tide.wait.inflight_read"):
            event.wait()
        self.stats['inflight_wait_blocks'] += 1
        self.stats['inflight_wait_time'] += time.time() - t0
        if waiting:
            diag.end("param.inflight_wait", waiting, target=self._foreground_iteration)

    def wait_for_prefetches(self) -> None:
        """Wait until queued and in-flight future reads have completed."""
        with tide_range("tide.wait.prefetch"):
            if hasattr(self, "future_prefetch_queue"):
                self.future_prefetch_queue.join()
            while True:
                with self.inflight_lock:
                    events = list(self.inflight_reads.values())
                if not events:
                    return
                for event in events:
                    with tide_range("tide.wait.inflight_read"):
                        event.wait()

    def _read_claimed_blocks(
        self,
        block_ids: List[int],
        result: Dict[int, torch.Tensor],
        cache_hits: List[int],
        log_flushing_hit: bool = False,
    ) -> Tuple[int, float]:
        """Read caller-owned misses from SSD and publish them to cache."""
        if not block_ids:
            return 0, 0.0

        to_read = []
        resolved_before_read = []
        for block_id in block_ids:
            tensor, source = self._lookup_cached_or_flushing(block_id)
            if tensor is not None:
                result[block_id] = tensor
                cache_hits.append(block_id)
                resolved_before_read.append(block_id)
                if log_flushing_hit and source == 'flushing':
                    print(f"[TieredCache] ⚠️ Race avoided: block {block_id} found in flushing_buffer")
            else:
                to_read.append(block_id)

        if resolved_before_read:
            self._complete_inflight_reads(resolved_before_read)

        if not to_read:
            return 0, 0.0

        try:
            loaded = self._read_current_storage_blocks(
                to_read,
                promote_flushing=False,
            )
            elapsed = float(loaded["read_elapsed"])
            bytes_read = int(loaded["physical_bytes"])
            read_blocks = int(loaded["physical_blocks"])
            self.stats['urgent_storage_read_calls'] += 1
            self.stats['urgent_storage_read_blocks'] += read_blocks
            self.stats['urgent_storage_read_time'] += elapsed
            self.stats['ssd_bytes_read_urgent'] += bytes_read
            self._record_io_event(
                operation="ssd_read_urgent",
                tier="ssd",
                origin_iteration=self._foreground_iteration,
                target_iteration=self._foreground_iteration,
                blocks=read_blocks,
                bytes=bytes_read,
                service_ms=elapsed * 1000.0,
            )

            result.update(loaded["blocks"])

            return read_blocks, elapsed
        finally:
            self._complete_inflight_reads(to_read)

    def _restore_failed_flush(
        self,
        dirty_blocks: Dict[int, torch.Tensor],
        block_versions: Dict[int, int],
        block_origin_iterations: Optional[Dict[int, int]] = None,
        origin_iteration: Optional[int] = None,
    ) -> None:
        """Return a failed or aborted flush batch to a retryable dirty state."""

        with self.cache_lock:
            for block_id, tensor in dirty_blocks.items():
                failed_version = int(block_versions.get(block_id, 0))
                current_version = int(self.block_versions.get(block_id, -1))
                if block_id not in self.cache_data and current_version <= failed_version:
                    self._store_cache_block_locked(block_id, tensor)
                    self.block_versions[block_id] = failed_version
                if current_version <= failed_version:
                    self.dirty_set.add(block_id)
                    failed_origin = (
                        block_origin_iterations.get(block_id)
                        if block_origin_iterations is not None
                        else origin_iteration
                    )
                    if failed_origin is not None:
                        self.block_origin_iterations[block_id] = int(failed_origin)
        with self.flushing_lock:
            for block_id in dirty_blocks:
                failed_version = int(block_versions.get(block_id, 0))
                current_entry = self.flushing_buffer.get(block_id)
                if current_entry is not None and int(current_entry[2]) <= failed_version:
                    self.flushing_buffer.pop(block_id, None)

    def _flush_dirty_blocks(
        self,
        dirty_blocks: Dict[int, torch.Tensor],
        block_versions: Optional[Dict[int, int]] = None,
        origin_iteration: Optional[int] = None,
        block_origin_iterations: Optional[Dict[int, int]] = None,
        mode: str = 'async',
    ):
        """Flush a batch of dirty blocks to SSD and clear flushing metadata."""
        self._check_storage_health()
        if not dirty_blocks:
            return

        block_versions = block_versions or {}
        barrier = self._state_flush_barrier
        if barrier is not None:
            try:
                barrier(list(dirty_blocks.keys()))
            except Exception as error:
                # Never persist parameters without their paired optimizer
                # state: abort this write and keep the blocks dirty for retry.
                self._restore_failed_flush(
                    dirty_blocks,
                    block_versions,
                    block_origin_iterations,
                    origin_iteration,
                )
                print(
                    f"[TieredCache] ERROR: state flush barrier failed for "
                    f"{len(dirty_blocks)} blocks; kept them dirty for retry: {error}"
                )
                raise RuntimeError(
                    f"state flush barrier failed: {error}"
                ) from error

        state_payloads = self._state_payloads_for_flush(dirty_blocks.keys(), block_versions)
        gaussian_bytes_written = sum(
            int(tensor.numel()) * int(tensor.element_size())
            for tensor in dirty_blocks.values()
        )
        state_bytes_written = sum(
            len(value[0].payload)
            if isinstance(value[0], StatePayload)
            else int(value[0].numel()) * int(value[0].element_size())
            for value in state_payloads.values()
        )
        bytes_written = gaussian_bytes_written + state_bytes_written
        t0 = time.time()
        try:
            with tide_range("tide.io.ssd.write.service"):
                write_kwargs = {"block_versions": block_versions or None}
                if state_payloads:
                    write_kwargs["block_states"] = state_payloads
                (getattr(self.storage, "write_blocks", None) or self.storage.write_patch)(dirty_blocks, **write_kwargs)
            elapsed = time.time() - t0
            if state_payloads:
                self._forget_flushed_states(dirty_blocks.keys(), block_versions)

            completed_state_notifications = []
            with self.flushing_lock:
                for block_id in dirty_blocks.keys():
                    flushed_version = block_versions.get(block_id)
                    current_entry = self.flushing_buffer.get(block_id)
                    if current_entry is None:
                        continue
                    _, _, buffered_version = current_entry
                    if flushed_version is None or buffered_version <= flushed_version:
                        self.flushing_buffer.pop(block_id, None)
                        if self._state_flush_complete_listeners:
                            completed_state_notifications.append(
                                (int(block_id), int(buffered_version))
                            )

            with self.cache_lock:
                for block_id in dirty_blocks.keys():
                    flushed_version = block_versions.get(block_id)
                    if flushed_version is None:
                        self.dirty_set.discard(block_id)
                        self.block_origin_iterations.pop(block_id, None)
                        continue
                    if self.block_versions.get(block_id, 0) == flushed_version:
                        self.dirty_set.discard(block_id)
                        self.block_origin_iterations.pop(block_id, None)

            # A block can be re-promoted to RAM while its SSD write is in
            # flight.  Notify the optimizer only when it is absent from both
            # cache_data and flushing_buffer after the write completes.
            if completed_state_notifications:
                with self.cache_lock:
                    still_cached = set(self.cache_data)
                with self.flushing_lock:
                    still_flushing = set(self.flushing_buffer)
                for block_id, version in completed_state_notifications:
                    if block_id not in still_cached and block_id not in still_flushing:
                        self._notify_state_listeners(
                            self._state_flush_complete_listeners,
                            block_id,
                            version,
                        )

            self.stats['flushes'] += 1
            if mode == 'async':
                self.stats['async_flush_jobs'] += 1
                self.stats['async_flush_blocks'] += len(dirty_blocks)
                self.stats['async_flush_time'] += elapsed
                self.stats['ssd_bytes_written_async'] += bytes_written
                self.stats['ssd_state_bytes_written_async'] += state_bytes_written
            else:
                self.stats['sync_flush_jobs'] += 1
                self.stats['sync_flush_blocks'] += len(dirty_blocks)
                self.stats['sync_flush_time'] += elapsed
                self.stats['ssd_bytes_written_sync'] += bytes_written
                self.stats['ssd_state_bytes_written_sync'] += state_bytes_written
            self.record_partitioned_io_events(
                operation=f"ssd_write_{mode}",
                tier="ssd",
                block_tensors=dirty_blocks,
                block_origin_iterations=block_origin_iterations,
                origin_iteration=origin_iteration,
                service_ms=elapsed * 1000.0,
            )
        except Exception as e:
            print(f"[TieredCache] ERROR during SSD write: {e}")
            self._restore_failed_flush(
                dirty_blocks,
                block_versions,
                block_origin_iterations,
                origin_iteration,
            )
            raise

    def _enqueue_dirty_flush(
        self,
        dirty_blocks: Dict[int, torch.Tensor],
        block_versions: Optional[Dict[int, int]] = None,
        origin_iteration: Optional[int] = None,
        block_origin_iterations: Optional[Dict[int, int]] = None,
        reason: str = 'background',
    ) -> bool:
        """Schedule dirty RAM blocks for background SSD writeback."""
        if not dirty_blocks:
            return True

        try:
            with tide_range("tide.io.ssd.write.submit"):
                self.flush_queue.put_nowait(
                    (
                        reason,
                        dirty_blocks,
                        block_versions or {},
                        None if origin_iteration is None else int(origin_iteration),
                        block_origin_iterations or {},
                    )
                )
            self.stats['async_flush_requests'] += 1
            return True
        except Full:
            self.stats['flush_queue_drops'] += 1
            print(f"[TieredCache] Flush queue full; falling back to synchronous write for {len(dirty_blocks)} blocks")
            return False

    def _flush_worker(self):
        """Background worker for async RAM->SSD dirty block writeback."""
        while self.flush_running or not self.flush_queue.empty():
            try:
                item = self.flush_queue.get(timeout=0.1)
            except Empty:
                continue

            try:
                if len(item) == 5:
                    (
                        reason,
                        dirty_blocks,
                        block_versions,
                        origin_iteration,
                        block_origin_iterations,
                    ) = item
                elif len(item) == 4:
                    reason, dirty_blocks, block_versions, origin_iteration = item
                    block_origin_iterations = None
                else:
                    reason, dirty_blocks, block_versions = item
                    origin_iteration = None
                    block_origin_iterations = None
                self._flush_dirty_blocks(
                    dirty_blocks,
                    block_versions=block_versions,
                    origin_iteration=origin_iteration,
                    block_origin_iterations=block_origin_iterations,
                    mode='async',
                )
            except Exception as e:
                print(f"[TieredCache] Flush worker error ({reason}): {e}")
            finally:
                self.flush_queue.task_done()

    def _future_prefetch_worker(self):
        """Background worker for SSD->RAM future block prefetch."""
        while self.future_prefetch_running or not self.future_prefetch_queue.empty():
            try:
                item = self.future_prefetch_queue.get(timeout=0.1)
            except Empty:
                continue

            enqueue_ns = None
            if (
                isinstance(item, tuple)
                and len(item) == 4
                and isinstance(item[2], (list, tuple, set))
            ):
                origin_iteration, target_iteration, block_ids, enqueue_ns = item
            elif (
                isinstance(item, tuple)
                and len(item) == 3
                and isinstance(item[2], (list, tuple, set))
            ):
                origin_iteration, target_iteration, block_ids = item
            elif (
                isinstance(item, tuple)
                and len(item) == 2
                and isinstance(item[1], (list, tuple, set))
            ):
                origin_iteration, target_iteration, block_ids = None, item[0], item[1]
            else:
                origin_iteration, target_iteration, block_ids = None, None, item
            block_ids = [int(block_id) for block_id in block_ids]
            if diag.active and enqueue_ns is not None:
                diag.end("cache.queue", enqueue_ns, items=len(block_ids), origin=origin_iteration,
                         target=target_iteration, span=True)
            paired = diag.start()
            with tide_range("tide.io.ssd.state.prefetch"):
                self._prefetch_states_for(block_ids)
            diag.end("cache.paired_state", paired, items=len(block_ids), origin=origin_iteration,
                     target=target_iteration)
            dequeue_ns = (
                time.perf_counter_ns() if self.timeline_enabled else None
            )
            if enqueue_ns is not None and dequeue_ns is not None:
                self._record_io_event(
                    operation="prefetch_queue_wait",
                    tier="cpu_queue",
                    lane="cpu",
                    origin_iteration=origin_iteration,
                    target_iteration=target_iteration,
                    blocks=len(block_ids),
                    bytes=0,
                    service_ms=(dequeue_ns - int(enqueue_ns)) / 1e6,
                    start_ns=int(enqueue_ns),
                    end_ns=dequeue_ns,
                )
            loaded_count = 0
            t0 = time.time()
            try:
                to_load = []
                for block_id in block_ids:
                    with tide_range("tide.cpu.cache.lookup"):
                        tensor, _ = self._lookup_cached_or_flushing(
                            block_id, promote_flushing=True
                        )
                    if tensor is None:
                        to_load.append(block_id)

                if to_load:
                    loaded = self._read_current_storage_blocks(
                        to_load,
                        promote_flushing=True,
                        diag_origin=origin_iteration, diag_target=target_iteration,
                    )
                    read_elapsed = float(loaded["read_elapsed"])
                    bytes_read = int(loaded["physical_bytes"])
                    read_blocks = int(loaded["physical_blocks"])
                    materialize_elapsed = float(
                        loaded["materialize_elapsed"]
                    )
                    self.stats['future_storage_read_calls'] += 1
                    self.stats['future_storage_read_blocks'] += read_blocks
                    self.stats['future_storage_read_time'] += read_elapsed
                    self.stats['ssd_bytes_read_future'] += bytes_read
                    read_event = {
                        "operation": "ssd_read_future",
                        "tier": "ssd",
                        "origin_iteration": origin_iteration,
                        "target_iteration": target_iteration,
                        "blocks": read_blocks,
                        "bytes": bytes_read,
                        "service_ms": read_elapsed * 1000.0,
                    }
                    if (
                        self.timeline_enabled
                        and int(loaded["read_attempts"]) == 1
                        and loaded["read_start_ns"] is not None
                    ):
                        read_event.update(
                            lane="ssd",
                            start_ns=int(loaded["read_start_ns"]),
                            end_ns=int(loaded["read_end_ns"]),
                        )
                    self._record_io_event(**read_event)
                    self._record_io_event(
                        operation="cpu_materialize_future",
                        tier="cpu_cache",
                        origin_iteration=origin_iteration,
                        target_iteration=target_iteration,
                        blocks=len(loaded["blocks"]),
                        bytes=sum(
                            self._tensor_nbytes(tensor)
                            for tensor in loaded["blocks"].values()
                        ),
                        service_ms=materialize_elapsed * 1000.0,
                    )
                    loaded_count += int(loaded["inserted"])
                    self.stats['future_materialize_time'] += materialize_elapsed

                cache_ready_ns = (
                    time.perf_counter_ns() if self.timeline_enabled else None
                )
                if enqueue_ns is not None and cache_ready_ns is not None:
                    self._record_io_event(
                        operation="prefetch_end_to_end",
                        tier="ssd_to_ram",
                        lane="cpu",
                        origin_iteration=origin_iteration,
                        target_iteration=target_iteration,
                        blocks=len(block_ids),
                        bytes=0,
                        service_ms=(cache_ready_ns - int(enqueue_ns)) / 1e6,
                        start_ns=int(enqueue_ns),
                        end_ns=cache_ready_ns,
                        status="cache_ready",
                    )

                elapsed = time.time() - t0
                self.stats['future_prefetch_jobs'] += 1
                self.stats['future_prefetch_blocks'] += int(loaded_count)
                self.stats['future_prefetch_time'] += elapsed
                if loaded_count:
                    self.stats['prefetches'] += int(loaded_count)
                eviction = diag.start()
                self._maybe_evict()
                diag.end("cache.prefetch_evict", eviction, items=loaded_count,
                         origin=origin_iteration, target=target_iteration)
            except Exception as e:
                failed_ns = (
                    time.perf_counter_ns() if self.timeline_enabled else None
                )
                if enqueue_ns is not None and failed_ns is not None:
                    self._record_io_event(
                        operation="prefetch_end_to_end",
                        tier="ssd_to_ram",
                        lane="cpu",
                        origin_iteration=origin_iteration,
                        target_iteration=target_iteration,
                        blocks=len(block_ids),
                        bytes=0,
                        service_ms=(failed_ns - int(enqueue_ns)) / 1e6,
                        start_ns=int(enqueue_ns),
                        end_ns=failed_ns,
                        status="failed",
                    )
                self.stats['future_prefetch_errors'] += 1
                print(f"[TieredCache] Future prefetch worker error: {e}")
            finally:
                waking = diag.start()
                self._complete_inflight_reads(block_ids)
                diag.end("cache.notify", waking, items=len(block_ids), origin=origin_iteration,
                         target=target_iteration, span=True)
                with self.future_lock:
                    for block_id in block_ids:
                        self.future_pending.discard(block_id)
                self.future_prefetch_queue.task_done()


    def _sync_worker(self):
        """Background worker for async D2H transfers."""
        while self.sync_running:
            try:
                # Get a sync request (the timeout allows shutdown); sync_from_gpu is the producer.
                item = self.sync_queue.get(timeout=0.1) # Block without consuming CPU while the queue is empty, then check sync_running every 0.1 seconds.
                block_id, gpu_tensor, cuda_stream = item

                if cuda_stream is not None:
                    with tide_range("tide.wait.gpu_writeback"):
                        cuda_stream.synchronize()

                with tide_range("tide.gpu.writeback.d2h"):
                    # Copy to CPU (pinned memory for faster transfer)
                    cpu_tensor = gpu_tensor.cpu().clone()

                # Update cache
                with self.cache_lock:
                    self._store_cache_block_locked(block_id, cpu_tensor)
                    self.block_versions[block_id] = self.block_versions.get(block_id, 0) + 1
                    self.dirty_set.add(block_id) # Mark as dirty so it is written back to SSD.

                self.stats['syncs'] += 1

                # Check if eviction is needed
                self._maybe_evict()

            except Empty:
                continue
            except Exception as e:
                print(f"[TieredCache] Sync worker error: {e}")

    def sync_from_gpu( # TODO: This assumes Adam runs on the GPU and updated values return to the CPU; a CPU optimizer would send gradients to the CPU and update them there.
        self,
        block_ids: List[int],
        gpu_tensors: List[torch.Tensor],
        cuda_stream: Optional[torch.cuda.Stream] = None
    ):
        """
        Asynchronously sync updated blocks from GPU to RAM.

        Called after optimizer.step() to persist gradient updates.

        Args:
            block_ids: List of block IDs
            gpu_tensors: List of corresponding GPU tensors
            cuda_stream: CUDA stream for async copy (optional)
        """
        if len(block_ids) != len(gpu_tensors):
            raise ValueError("block_ids and gpu_tensors must have same length")

        for block_id, gpu_tensor in zip(block_ids, gpu_tensors):
            # Enqueue async sync (non-blocking)
            self.sync_queue.put((block_id, gpu_tensor, cuda_stream))

    def _is_valid_block_tensor(
        self,
        block_id: int,
        tensor: Optional[torch.Tensor],
        context: str,
    ) -> bool:
        if tensor is None or tensor.numel() == 0:
            print(f"[TieredCache] WARNING: skip empty block {block_id} during {context}")
            return False
        if tensor.dim() != 2 or tensor.shape[1] != self.point_dim:
            raise ValueError(
                f"Invalid block {block_id} shape {tuple(tensor.shape)} during {context}; "
                f"expected (*, {self.point_dim})"
            )
        if tensor.shape[0] > self.block_size:
            raise ValueError(
                f"Invalid block {block_id} rows {tensor.shape[0]} during {context}; "
                f"expected at most {self.block_size}"
            )
        return True

    def upsert_dirty_blocks(self, block_tensors: Dict[int, torch.Tensor], clone: bool = False) -> int:
        """Refresh RAM cache entries from CPU tensors and mark them dirty.

        This path is used by the paper-mode bridge after GPU resident updates:
        modified blocks are staged in the warm RAM cache before background SSD
        writeback is scheduled.
        """
        self._check_storage_health()
        if not block_tensors:
            return 0

        staged = 0
        with self.cache_lock:
            for block_id, tensor in block_tensors.items():
                cached_tensor = self._clone_cache_block(tensor)
                if not self._is_valid_block_tensor(block_id, cached_tensor, 'upsert_dirty_blocks'):
                    continue
                self._store_cache_block_locked(block_id, cached_tensor)
                self.block_versions[block_id] = self.block_versions.get(block_id, 0) + 1
                self.dirty_set.add(block_id)
                staged += 1

        self._maybe_evict()
        return staged

    def upsert_dirty_block_batch(
        self,
        block_tensors: Dict[int, torch.Tensor],
        block_versions: Optional[Dict[int, int]] = None,
        origin_iteration: Optional[int] = None,
        block_origin_iterations: Optional[Dict[int, int]] = None,
    ) -> int:
        """Copy staged writeback views into independently owned cache blocks."""
        self._check_storage_health()
        if not block_tensors:
            return 0

        items = []
        for block_id, tensor in block_tensors.items():
            if not self._is_valid_block_tensor(
                block_id, tensor, 'upsert_dirty_block_batch'
            ):
                continue
            items.append((int(block_id), tensor))
        if not items:
            return 0

        candidates = []
        with diag.lock(self.cache_lock, "cache.commit_check"):
            for block_id, tensor in items:
                current_version = int(self.block_versions.get(block_id, 0))
                incoming_version = (
                    current_version + 1
                    if block_versions is None
                    else int(block_versions[block_id])
                )
                if incoming_version > current_version:
                    candidates.append(
                        (block_id, tensor, incoming_version)
                    )
        cloning = diag.start()
        candidates = [
            (block_id, self._clone_cache_block(tensor), incoming_version)
            for block_id, tensor, incoming_version in candidates
        ]
        diag.end("cache.commit_clone", cloning, items=len(candidates), span=True)

        staged = 0
        with diag.lock(self.cache_lock, "cache.commit_publish"):
            for block_id, owned, incoming_version in candidates:
                current_version = int(self.block_versions.get(block_id, 0))
                if incoming_version <= current_version:
                    continue
                self._store_cache_block_locked(block_id, owned)
                self.block_versions[block_id] = incoming_version
                if (self._pending_extent_versions
                        and block_id not in self._snapshot_versions
                        and self._pending_extent_versions.get(block_id) == incoming_version):
                    self._pending_extent_versions.pop(block_id)
                block_origin = (
                    block_origin_iterations.get(block_id)
                    if block_origin_iterations is not None
                    else origin_iteration
                )
                if block_origin is not None:
                    self.block_origin_iterations[block_id] = int(block_origin)
                self.dirty_set.add(block_id)
                staged += 1

        self._maybe_evict()
        return staged

    def submit_dirty_blocks(self, block_ids: List[int], clone: bool = True, reason: str = 'paper_writeback') -> int:
        """Submit dirty RAM blocks for asynchronous SSD writeback."""
        self._check_storage_health()
        if not block_ids:
            return 0

        dirty_blocks: Dict[int, torch.Tensor] = {}
        dirty_versions: Dict[int, int] = {}
        dirty_origins: Dict[int, int] = {}

        with self.cache_lock:
            for block_id in block_ids:
                if block_id in self._pending_extent_versions:
                    continue
                if block_id not in self.cache_data or block_id not in self.dirty_set:
                    continue
                tensor = self.cache_data[block_id]
                if not self._is_valid_block_tensor(block_id, tensor, 'submit_dirty_blocks'):
                    self.dirty_set.discard(block_id)
                    continue
                dirty_blocks[block_id] = tensor.clone() if clone else tensor
                dirty_versions[block_id] = self.block_versions.get(block_id, 0)
                if block_id in self.block_origin_iterations:
                    dirty_origins[block_id] = int(
                        self.block_origin_iterations[block_id]
                    )

        if not dirty_blocks:
            return 0

        with self.flushing_lock:
            current_time = time.time()
            for block_id, tensor in dirty_blocks.items():
                version = dirty_versions.get(block_id, 0)
                existing = self.flushing_buffer.get(block_id)
                if existing is None or existing[2] <= version:
                    self.flushing_buffer[block_id] = (tensor, current_time, version)

        enqueued = self._enqueue_dirty_flush(
            dirty_blocks,
            block_versions=dirty_versions,
            block_origin_iterations=dirty_origins,
            reason=reason,
        )
        if not enqueued:
            self._flush_dirty_blocks(
                dirty_blocks,
                block_versions=dirty_versions,
                block_origin_iterations=dirty_origins,
                mode='sync',
            )

        return len(dirty_blocks)

    def prefetch(
        self,
        needed_block_ids: List[int],
        future_block_ids: Optional[List[int]] = None
    ) -> Dict[int, torch.Tensor]:
        """
        Prefetch blocks from cache or SSD.

        Args:
            needed_block_ids: Blocks needed immediately
            future_block_ids: Blocks that will be needed soon (for prefetching)

        Returns:
            Dictionary mapping block_id -> tensor (CPU)
        """
        self._check_storage_health()
        result = {}
        cache_hits = []
        read_ids = []
        wait_entries = []
        seen_block_ids = set()
        self.stats['urgent_prefetch_calls'] += 1

        # Check order: cache_data -> flushing_buffer -> in-flight read -> SSD.
        for raw_block_id in needed_block_ids:
            block_id = int(raw_block_id)
            if block_id in seen_block_ids:
                continue
            seen_block_ids.add(block_id)

            with tide_range("tide.cpu.cache.lookup"):
                tensor, source = self._lookup_cached_or_flushing(block_id)
            if tensor is not None:
                result[block_id] = tensor
                cache_hits.append(block_id)
                if source == 'flushing':
                    print(f"[TieredCache] ⚠️ Race avoided: block {block_id} found in flushing_buffer")
                continue

            event, claimed = self._reserve_inflight_read(block_id)
            if claimed:
                read_ids.append(block_id)
            else:
                wait_entries.append((block_id, event))

        actual_reads, read_time = self._read_claimed_blocks(
            read_ids,
            result,
            cache_hits,
            log_flushing_hit=True,
        )

        while wait_entries:
            fallback_ids = []
            next_wait_entries = []
            for block_id, event in wait_entries:
                self._wait_for_inflight_read(event)
                with tide_range("tide.cpu.cache.lookup"):
                    tensor, source = self._lookup_cached_or_flushing(block_id)
                if tensor is not None:
                    result[block_id] = tensor
                    cache_hits.append(block_id)
                    if source == 'flushing':
                        print(f"[TieredCache] ⚠️ Race avoided: block {block_id} found in flushing_buffer")
                    continue

                retry_event, claimed = self._reserve_inflight_read(block_id)
                if claimed:
                    fallback_ids.append(block_id)
                    self.stats['inflight_fallback_blocks'] += 1
                else:
                    next_wait_entries.append((block_id, retry_event))

            fallback_reads, fallback_time = self._read_claimed_blocks(
                fallback_ids,
                result,
                cache_hits,
                log_flushing_hit=True,
            )
            actual_reads += fallback_reads
            read_time += fallback_time
            wait_entries = next_wait_entries

        self.stats['urgent_prefetch_blocks'] += actual_reads
        self.stats['urgent_prefetch_miss_blocks'] += actual_reads
        self.stats['urgent_prefetch_time'] += read_time

        # Update stats
        self.stats['cache_hits'] += len(cache_hits)
        self.stats['cache_misses'] += actual_reads

        # Background prefetch for future blocks
        # if future_block_ids:
        #     self._background_prefetch(future_block_ids)

        # Trigger eviction if needed
        self._maybe_evict()

        return result

    def prefetch_future(
        self,
        block_ids: List[int],
        *,
        target_iteration: Optional[int] = None,
    ) -> int:
        """Prefetch future blocks in background without blocking urgent fetches."""
        self._check_storage_health()
        to_prefetch = []
        skipped = 0

        with self.cache_lock:
            for block_id in sorted(set(int(block_id) for block_id in block_ids)):
                if block_id in self.cache_data:
                    self.cache_data.move_to_end(block_id)
                    skipped += 1
                    continue

                with self.flushing_lock:
                    flushing_entry = self.flushing_buffer.get(block_id)
                if flushing_entry is not None:
                    tensor, _, version = flushing_entry
                    self._store_cache_block_locked(block_id, tensor)
                    self.block_versions[block_id] = max(
                        self.block_versions.get(block_id, 0),
                        int(version),
                    )
                    skipped += 1
                    continue

                with self.future_lock:
                    if block_id in self.future_pending:
                        skipped += 1
                        continue
                    _, claimed = self._reserve_inflight_read(block_id)
                    if not claimed:
                        skipped += 1
                        continue
                    self.future_pending.add(block_id)
                to_prefetch.append(block_id)

        self.stats['future_prefetch_skipped'] += int(skipped)

        if not to_prefetch:
            return 0

        enqueue_ns = time.perf_counter_ns() if self.timeline_enabled else (diag.start() or None)
        try:
            item = (
                    self._foreground_iteration,
                    None if target_iteration is None else int(target_iteration),
                    to_prefetch,
                )
            if enqueue_ns is not None:
                item += (enqueue_ns,)
            with tide_range("tide.io.ssd.read.submit"):
                self.future_prefetch_queue.put_nowait(item)
            if self.timeline_enabled and enqueue_ns is not None:
                self._record_io_event(
                    operation="prefetch_hint_enqueue",
                    tier="cpu_queue",
                    lane="cpu",
                    origin_iteration=self._foreground_iteration,
                    target_iteration=target_iteration,
                    blocks=len(to_prefetch),
                    bytes=0,
                    service_ms=0.0,
                    start_ns=enqueue_ns,
                    end_ns=enqueue_ns,
                    status="submitted",
                )
            self.stats['future_prefetch_submitted'] += len(to_prefetch)
            self.stats['future_prefetch_reserved'] += len(to_prefetch)
            return len(to_prefetch)
        except Full:
            self._complete_inflight_reads(to_prefetch)
            with self.future_lock:
                for block_id in to_prefetch:
                    self.future_pending.discard(block_id)
            if enqueue_ns is not None:
                dropped_ns = time.perf_counter_ns()
                self._record_io_event(
                    operation="prefetch_hint_enqueue",
                    tier="cpu_queue",
                    lane="cpu",
                    origin_iteration=self._foreground_iteration,
                    target_iteration=target_iteration,
                    blocks=len(to_prefetch),
                    bytes=0,
                    service_ms=(dropped_ns - enqueue_ns) / 1e6,
                    start_ns=enqueue_ns,
                    end_ns=dropped_ns,
                    status="dropped_queue_full",
                )
            self.stats['future_prefetch_dropped'] += len(to_prefetch)
            print(f"[TieredCache] Future prefetch queue full; dropped {len(to_prefetch)} blocks")
            return 0

    def _maybe_evict(self):
        """Check RAM usage and trigger eviction if needed."""
        current_usage = self._get_ram_usage()
        threshold_bytes = self.max_ram_bytes * self.eviction_threshold

        if current_usage > threshold_bytes:
            # Match upstream: reclaim 20% of the current cache block count,
            # leaving headroom before the next automatic eviction.
            self.evict_and_flush()

    def _get_ram_usage(self) -> int:
        """Get physical bytes owned by resident cache entries."""
        with self.cache_lock:
            return int(self._resident_ram_bytes)

    def _get_flushing_ram_usage(self) -> int:
        with self.flushing_lock:
            return self._unique_storage_bytes(
                entry[0] for entry in self.flushing_buffer.values()
            )

    def _get_managed_ram_usage(self) -> int:
        with self.cache_lock:
            with self.flushing_lock:
                tensors = list(self.cache_data.values())
                tensors.extend(
                    entry[0] for entry in self.flushing_buffer.values()
                )
                return self._unique_storage_bytes(tensors)

    def evict_and_flush(
        self,
        num_blocks: Optional[int] = None,
        target_ram_bytes: Optional[int] = None,
    ):
        """
        Evict blocks from RAM cache using LRU policy.

        Critical logic (RACE CONDITION FIXED):
        - Clean blocks: Just remove from cache
        - Dirty blocks: Move to flushing_buffer -> Flush to SSD -> Remove from flushing_buffer
        
        This prevents race condition where:
        1. evict removes block from cache
        2. prefetch reads stale data from SSD (write not finished)
        3. prefetch overwrites cache with stale data

        Args:
            num_blocks: Number of blocks to evict (default: evict 20% of cache)
        """
        if num_blocks is None and target_ram_bytes is None:
            num_blocks = max(1, int(len(self.cache_data) * 0.2))

        victims = []
        clean_victims = []
        dirty_victims = {}
        dirty_versions = {}
        dirty_origins = {}

        eviction = diag.start()
        with diag.lock(self.cache_lock, "cache.evict"):
            resident_bytes = int(self._resident_ram_bytes)
            max_victims = (
                len(self.cache_data)
                if num_blocks is None
                else min(int(num_blocks), len(self.cache_data))
            )
            # Select victims from LRU tail
            for _ in range(len(self.cache_data)):
                if len(victims) >= max_victims:
                    break
                if (
                    target_ram_bytes is not None
                    and resident_bytes <= int(target_ram_bytes)
                ):
                    break

                if self._pending_extent_versions:
                    oldest = next(iter(self.cache_data))
                    if oldest in self._pending_extent_versions:
                        self.cache_data.move_to_end(oldest)
                        continue
                # Pop from front (oldest)
                block_id, tensor = self._pop_lru_cache_block_locked()
                victims.append(block_id)
                resident_bytes -= self._tensor_nbytes(tensor)

                # Check if dirty (a block carrying an attached state payload
                # must also be written so the pair stays in one patch).
                with self.state_payloads_lock:
                    has_state = block_id in self.state_payloads
                pending = self._state_pending_predicate
                if not has_state and pending is not None:
                    # An encode still in flight means the payload is not
                    # attached yet; write the block back so its state lands in
                    # the same patch.  The flush barrier waits for the encode.
                    has_state = bool(pending(block_id))
                if block_id in self.dirty_set or has_state:
                    if not self._is_valid_block_tensor(block_id, tensor, 'evict_and_flush'):
                        self.dirty_set.discard(block_id)
                        continue
                    dirty_victims[block_id] = tensor
                    version = int(self.block_versions.get(block_id, 0))
                    if block_id not in self.dirty_set:
                        version += 1
                        self.block_versions[block_id] = version
                        self.dirty_set.add(block_id)
                    dirty_versions[block_id] = version
                    if block_id in self.block_origin_iterations:
                        dirty_origins[block_id] = int(
                            self.block_origin_iterations[block_id]
                        )
                    # Publish under cache_lock so readers cannot observe a gap.
                    with self.flushing_lock:
                        version = int(dirty_versions[block_id])
                        existing = self.flushing_buffer.get(block_id)
                        if existing is None or int(existing[2]) <= version:
                            self.flushing_buffer[block_id] = (
                                tensor,
                                time.time(),
                                version,
                            )
                elif self._state_eviction_listeners:
                    clean_victims.append(
                        (int(block_id), int(self.block_versions.get(block_id, 0)))
                    )

        for block_id, version in clean_victims:
            self._notify_state_listeners(
                self._state_eviction_listeners,
                block_id,
                version,
            )

        # Flush dirty blocks to SSD on the background writeback worker.
        if dirty_victims:
            enqueued = self._enqueue_dirty_flush(
                dirty_victims,
                block_versions=dirty_versions,
                block_origin_iterations=dirty_origins,
                reason='evict',
            )
            if not enqueued:
                self._flush_dirty_blocks(
                    dirty_victims,
                    block_versions=dirty_versions,
                    block_origin_iterations=dirty_origins,
                    mode='sync',
                )

        self.stats['evictions'] += len(victims)
        diag.end("cache.eviction", eviction, items=len(victims), span=True)

        if victims:
            print(f"[TieredCache] Evicted {len(victims)} blocks ({len(dirty_victims)} dirty)")

    def flush_all_dirty(self):
        """Flush all dirty blocks to SSD (e.g., at end of epoch)."""
        self._check_storage_health()
        with self.cache_lock:
            if self._pending_extent_versions:
                raise RuntimeError("cannot flush incomplete parameter/state writebacks")
            dirty_blocks = {
                block_id: self.cache_data[block_id]
                for block_id in self.dirty_set
                if block_id in self.cache_data
            }
            dirty_versions = {
                block_id: self.block_versions.get(block_id, 0)
                for block_id in dirty_blocks.keys()
            }
            dirty_origins = {
                block_id: int(self.block_origin_iterations[block_id])
                for block_id in dirty_blocks
                if block_id in self.block_origin_iterations
            }

        if dirty_blocks:
            print(f"[TieredCache] Flushing {len(dirty_blocks)} dirty blocks to SSD")

            with self.flushing_lock:
                current_time = time.time()
                for block_id, tensor in dirty_blocks.items():
                    version = dirty_versions.get(block_id, self.block_versions.get(block_id, 0))
                    self.flushing_buffer[block_id] = (tensor, current_time, version)

            self._flush_dirty_blocks(
                dirty_blocks,
                block_versions=dirty_versions,
                block_origin_iterations=dirty_origins,
                mode='sync',
            )

    def get_io_counters(self) -> Dict[str, float]:
        """Constant-size hot-path counters; deliberately no cache walk or lock."""
        return dict(self.stats)

    def get_stats(self) -> Dict:
        """Get cache statistics."""
        with self.cache_lock:
            cache_size = len(self.cache_data)
            dirty_count = len(self.dirty_set)
            ram_usage_mb = self._get_ram_usage() / 1024 / 1024
        
        with self.flushing_lock:
            flushing_count = len(self.flushing_buffer)
        flushing_ram_usage_mb = self._get_flushing_ram_usage() / 1024 / 1024
        managed_ram_usage_mb = self._get_managed_ram_usage() / 1024 / 1024

        flush_queue_size = self.flush_queue.qsize() if hasattr(self, 'flush_queue') else 0
        future_queue_size = self.future_prefetch_queue.qsize() if hasattr(self, 'future_prefetch_queue') else 0
        with self.future_lock:
            future_pending_count = len(self.future_pending)
        with self.inflight_lock:
            inflight_read_count = len(self.inflight_reads)

        hit_rate = 0.0
        total_accesses = self.stats['cache_hits'] + self.stats['cache_misses']
        if total_accesses > 0:
            hit_rate = self.stats['cache_hits'] / total_accesses

        return {
            **self.stats,
            'cache_size': cache_size,
            'dirty_blocks': dirty_count,
            'flushing_blocks': flushing_count,  # [NEW]
            'flush_queue_size': flush_queue_size,
            'future_queue_size': future_queue_size,
            'future_pending_blocks': future_pending_count,
            'future_prefetch_queue_size': future_queue_size,
            'future_prefetch_pending': future_pending_count,
            'inflight_read_blocks': inflight_read_count,
            'ram_usage_mb': ram_usage_mb,
            'flushing_ram_usage_mb': flushing_ram_usage_mb,
            'managed_ram_usage_mb': managed_ram_usage_mb,
            'hit_rate': hit_rate,
            'max_ram_mb': self.max_ram_bytes / 1024 / 1024
        }

    def shutdown(self):
        """Shutdown cache manager and flush all dirty blocks."""
        self._log("[TieredCache] Shutting down...")

        self.sync_running = False
        if self.sync_thread:
            self.sync_thread.join(timeout=5.0)

        if self.flush_thread:
            self.flush_queue.join()

        if self.future_prefetch_thread:
            self.future_prefetch_queue.join()

        self.flush_all_dirty()

        self.future_prefetch_running = False
        if self.future_prefetch_thread:
            self.future_prefetch_thread.join(timeout=5.0)

        self.flush_running = False
        if self.flush_thread:
            self.flush_thread.join(timeout=5.0)

        max_wait = 10.0  # seconds
        start_time = time.time()
        while True:
            with self.flushing_lock:
                if not self.flushing_buffer:
                    break
                remaining = len(self.flushing_buffer)

            if time.time() - start_time > max_wait:
                print(f"[TieredCache] WARNING: {remaining} blocks still in flushing_buffer after {max_wait}s")
                break

            time.sleep(0.1)

        with self.state_payloads_lock:
            self._state_reads_closed = True
            for flight in self._state_reads.values():
                flight.wake()
            self._state_reads.clear()
            self.state_payloads.clear()
            self._state_payload_bytes = 0
            self._clean_state_cache_epoch += 1
            self._clean_state_read_cache.clear()
            self._clean_state_cache_bytes = 0

        stats = self.get_stats()
        print(
            "[TieredCache] Shutdown summary: "
            f"hits={stats.get('cache_hits', 0)} "
            f"misses={stats.get('cache_misses', 0)} "
            f"hit_rate={stats.get('hit_rate', 0.0):.3f} "
            f"dirty={stats.get('dirty_blocks', 0)} "
            f"sync_flush_blocks={stats.get('sync_flush_blocks', 0)} "
            f"ram_mb={stats.get('ram_usage_mb', 0.0):.1f}"
        )
