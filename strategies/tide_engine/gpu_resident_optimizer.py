from .phase_clock import phase, timed_phase
import math
from contextlib import ExitStack, contextmanager, nullcontext
import queue as queue_module
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
import torch
from utils import scaling_diag as diag

from storage.state_errors import DecoderBusy
from storage.optimizer_state_ssd import SSDOptimizerStateStore

if TYPE_CHECKING:
    from storage.state_quantization_triton_batch import ResidentStateDescriptor
from storage.state_quantization import (
    DEFAULT_QTILE_SIZE,
    StatePayload,
    decode_state,
    encode_state,
    validate_state_payload,
)
from storage.state_prefetch import StatePrefetchManager, empty_metrics, state_batches, state_range
from storage.state_fixed_quantization import SUPPORTED_QTILE_SIZES
from storage.state_staging_pool import MAX_SNAPSHOT_BLOCKS


@dataclass(frozen=True)
class OwnedResidentBlocks:
    """Validated once before distributed parameter and state admission."""

    blocks: frozenset
    owner: np.ndarray
    rank: int

    def __post_init__(self):
        if not isinstance(self.blocks, frozenset) or self.owner.ndim != 1:
            raise ValueError("Expected immutable block IDs and a one-dimensional owner table")
        invalid = [b for b in self.blocks
                   if b < 0 or b >= self.owner.size or int(self.owner[b]) != self.rank]
        if invalid:
            raise RuntimeError(
                f"resident_ssd_cache received non-owner resident blocks on rank "
                f"{self.rank}: {sorted(invalid)[:8]}"
            )


@dataclass(frozen=True)
class TrustedSparseLocalIds:
    """Internal producer credential; the tensor must remain sorted and unmodified."""

    ids: torch.Tensor
    manager_id: int
    layout_version: int
    numel: int
    data_ptr: int
    gradient_rows: Optional[torch.Tensor] = None
    source_count: int = 0

    @classmethod
    def from_sorted_unique(cls, ids, manager):
        version = getattr(manager, "layout_version", None)
        if version is None:
            return ids
        return cls(ids, id(manager), version, ids.numel(), ids.data_ptr())

    @classmethod
    def from_active_rows(cls, active_ids, touched, manager):
        """Bind the same checked selection to parameter and gradient rows."""
        touched = touched.contiguous()
        ids = active_ids.index_select(0, touched)
        version = getattr(manager, "layout_version", None)
        if version is None:
            return ids
        return cls(ids, id(manager), version, ids.numel(), ids.data_ptr(),
                   touched, active_ids.numel())


@dataclass(frozen=True)
class _CachedWorkingSetLayout:
    key: tuple
    layout: tuple
    starts: Optional[torch.Tensor]
    ends: Optional[torch.Tensor]
    slots: torch.Tensor


@dataclass
class _StateEncodeJob:
    """One submitted background state encoding.

    ``staging`` is an independent GPU copy of the evicted slot, so the encode
    never reads a slot that the next residency update may have overwritten.
    """

    block_id: int
    row_count: int
    step: int
    version: int
    staging: Optional[torch.Tensor]
    ready: Optional[torch.cuda.Event] = None
    layout: str = "aos"
    done: threading.Event = field(default_factory=threading.Event)
    error: Optional[BaseException] = None
    snapshot_control: Any = None
    staging_lease: Any = None
    ownership: str = "producer"
    ownership_lock: Any = field(default_factory=threading.RLock)
    source_iteration: int = -1


@dataclass
class _PendingStateRestoreEvent:
    """Keep current-stream fallback writes visible to deferred restore barriers."""

    event: Any
    stats: Dict[str, float] = field(default_factory=dict)

    def poll(self):
        return self.event.query()

    def finish(self):
        self.event.synchronize()


try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - torch CUDA wheels normally provide Triton.
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def _fused_resident_adam_kernel(
        param_ptr,
        grad_ptr,
        grad_rows_ptr,
        exp_avg_ptr,
        exp_avg_sq_ptr,
        local_rows_ptr,
        state_rows_ptr,
        state_slots_ptr,
        bias_correction1_ptr,
        denom_scale_ptr,
        n_rows,
        learning_rate,
        beta1,
        beta2,
        eps,
        batch_size,
        UPDATE_CLIP_LR_MULTIPLE: tl.constexpr,
        WIDTH: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        total = n_rows * WIDTH
        mask = offsets < total
        row = offsets // WIDTH
        col = offsets - row * WIDTH

        local_row = tl.load(local_rows_ptr + row, mask=mask, other=0)
        state_row = tl.load(state_rows_ptr + row, mask=mask, other=0)
        state_slot = tl.load(state_slots_ptr + row, mask=mask, other=0)

        if grad_rows_ptr is not None:
            grad_row = tl.load(grad_rows_ptr + row, mask=mask, other=0)
            grad_offset = grad_row * WIDTH + col
        else:
            grad_offset = offsets
        grad = tl.load(grad_ptr + grad_offset, mask=mask, other=0.0).to(tl.float32)
        grad = grad / batch_size

        state_offset = state_row * WIDTH + col
        param_offset = local_row * WIDTH + col
        exp_avg = tl.load(exp_avg_ptr + state_offset, mask=mask, other=0.0).to(tl.float32)
        exp_avg_sq = tl.load(exp_avg_sq_ptr + state_offset, mask=mask, other=0.0).to(tl.float32)

        exp_avg = beta1 * exp_avg + (1.0 - beta1) * grad
        exp_avg_sq = beta2 * exp_avg_sq + (1.0 - beta2) * grad * grad

        bias_correction1 = tl.load(
            bias_correction1_ptr + state_slot, mask=mask, other=1.0
        ).to(tl.float32)
        denom_scale = tl.load(
            denom_scale_ptr + state_slot, mask=mask, other=1.0
        ).to(tl.float32)
        denom = tl.sqrt(exp_avg_sq) / denom_scale + eps

        param = tl.load(param_ptr + param_offset, mask=mask, other=0.0).to(tl.float32)
        if UPDATE_CLIP_LR_MULTIPLE > 0.0:
            update = (learning_rate / bias_correction1) * exp_avg / denom
            limit = tl.abs(learning_rate) * UPDATE_CLIP_LR_MULTIPLE
            # Comparisons preserve NaN updates; clipping does not repair state.
            update = tl.where(update < -limit, -limit, tl.where(update > limit, limit, update))
            param -= update
        else:
            param -= (learning_rate / bias_correction1) * exp_avg / denom

        tl.store(exp_avg_ptr + state_offset, exp_avg, mask=mask)
        tl.store(exp_avg_sq_ptr + state_offset, exp_avg_sq, mask=mask)
        tl.store(param_ptr + param_offset, param, mask=mask)


class GPUResidentAdam:
    """Adam with moments stored for the current resident block set.

    The default ``resident_blocks`` mode keeps state only in GPU slots. The
    ``resident_cpu_cache`` snapshots evicted Adam state to CPU memory, while
    ``resident_ssd_cache`` adds an SSD tier that follows the Gaussian RAM cache
    lifecycle. Both modes restore state on a later admission. The update itself
    is vectorized over every touched row, avoiding the former block-by-component
    Python loop and its hundreds of thousands of tiny CUDA kernels.
    """

    COMPONENT_SPECS = (
        ("xyz", "_xyz", 3, 0),
        ("opacity", "_opacity", 1, 1),
        ("scaling", "_scaling", 3, 2),
        ("rotation", "_rotation", 4, 3),
        ("features_dc", "_features_dc", 3, 4),
        ("features_rest", "_features_rest", 45, 5),
    )
    TOTAL_WIDTH = sum(spec[2] for spec in COMPONENT_SPECS)
    GROUP_COLUMN_INDICES = (0, 3, 4, 7, 11, 14)

    def __init__(
        self,
        batch_size: int = 1,
        block_size: int = 4096,
        capacity_blocks: int = 0,
        device: str = "cuda",
        update_clip_lr_multiple: float = 0.0,
    ):
        self.update_clip_lr_multiple = float(update_clip_lr_multiple)
        if not math.isfinite(self.update_clip_lr_multiple) or self.update_clip_lr_multiple < 0.0:
            raise ValueError("update_clip_lr_multiple must be finite and non-negative")
        self.batch_size = int(batch_size)
        self.block_size = int(block_size)
        self.capacity_blocks = max(0, int(capacity_blocks))
        self.device = torch.device(device)
        if (
            self.device.type == "cuda"
            and self.device.index is None
            and torch.cuda.is_available()
        ):
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.state_mode = "resident_blocks"

        self._resident_blocks = set()
        self._resident_block_steps = 0
        self._resident_admissions = 0

        self._slot_map_version: int = 0
        self._storage_version: int = 0
        self._resident_state_descriptors = {}
        self._cached_working_set_layout: Optional[_CachedWorkingSetLayout] = None
        self._metadata_cpu: Optional[torch.Tensor] = None
        self._allocated_slots = 0
        self._block_to_slot: Dict[int, int] = {}
        self._slot_to_block: List[Optional[int]] = []
        self._free_slots: List[int] = []
        self._slot_steps: List[int] = []
        self._slot_initialized: List[bool] = []
        self._slot_row_counts: List[int] = []
        self._exp_avg: Dict[str, torch.Tensor] = {}
        self._exp_avg_sq: Dict[str, torch.Tensor] = {}
        self._bias_correction1: Optional[torch.Tensor] = None
        self._denom_scale: Optional[torch.Tensor] = None
        self._persistent_state_enabled = False
        self._state_extent_enabled = False
        self._state_extent_cache = None
        self._state_quantization = "off"
        self._state_fixed_profile = None
        self._state_quant_tile_size = DEFAULT_QTILE_SIZE
        self._cpu_state_cache: Dict[int, Dict[str, Any]] = {}
        self._cpu_state_lru: "OrderedDict[int, None]" = OrderedDict()
        self._cpu_state_cache_bytes = 0
        self._state_versions: Dict[int, int] = {}
        self._cpu_blocks_unavailable = set()
        # Only foreground mutations and lifecycle operations use this gate.
        # Neither cache publishers nor encode/prefetch workers acquire it.
        self._admission_lock = threading.RLock()
        self._state_lock = threading.RLock()
        self._state_generation_lock = threading.Lock()
        self._state_generations = {}
        self._prefetch_resident = set()
        self._state_prefetch_manager = None
        self._state_admission_claims = {}
        self._state_batch_decoder = None
        self._deferred_state_restores = []
        self._pending_restore_event = None
        self._state_prefetch_bytes: Optional[int] = None
        self._state_decoder_lock = threading.Lock()
        self._state_snapshot_backend = "pooled"
        self._state_staging_pool = None
        self._state_snapshot_producer_lock = threading.RLock()
        self._state_transfer_timeline_enabled = False
        self._state_transfer_summary_enabled = False
        self._state_transfer_events = []
        self._ssd_state_store: Optional[SSDOptimizerStateStore] = None
        self._gaussian_cache = None
        self._state_block_owner = None
        self._state_owner_source = None
        self._state_owner_rank = None

        self._logical_state_blocks = 0
        self._logical_state_bytes = 0
        self._residency_corrupted = False
        self._stats = {
            "state_mode": "resident_blocks",
            "resident_target_blocks": 0,
            "resident_state_blocks": 0,
            "resident_state_bytes": 0,
            "allocated_state_bytes": 0,
            "cold_restarts": 0,
            "state_evictions": 0,
            "optimizer_rows_touched_total": 0,
            "cold_restarted_rows_touched_total": 0,
            "mean_resident_streak": 0.0,
            "persistent_state_blocks": 0,
            "persistent_state_bytes": 0,
            "persistent_state_hits": 0,
            "persistent_state_misses": 0,
            "persistent_state_saves": 0,
            "persistent_state_restores": 0,
            "persistent_state_ssd_writebacks": 0,
            "persistent_state_ssd_hits": 0,
            "persistent_state_cpu_hits": 0,
            "persistent_state_index_writes": 0,
            "persistent_state_warnings": 0,
            "state_owner_rank": -1,
            "owner_violations": 0,
            "state_evict_d2h_ms": 0.0,
            "state_admit_h2d_ms": 0.0,
            "state_load_from_ssd_ms": 0.0,
            "persistent_state_stats_ms": 0.0,
            "state_quantization": "off",
            "state_quantized_bytes": 0,
            "state_raw_bytes": 0,
            "state_zero_tiles": 0,
            "state_sparse_tiles": 0,
            "state_fp16_fallback_tiles": 0,
            "state_fp32_fallback_tiles": 0,
            "state_encode_ms": 0.0,
            "state_decode_ms": 0.0,
            "encode_wait_ms": 0.0,
            "encode_wait_blocks": 0,
            "encode_backpressure_ms": 0.0,
            "encode_queue_depth": 0,
            "encode_queue_capacity": 0,
            "encode_sync_fallbacks": 0,
            "encode_errors": 0,
        }
        self._state_timing_baseline = {}
        # Background encoding of evicted state.  The worker owns the encode and
        # the payload attach; the training thread only snapshots and submits.
        self._state_encode_queue: Optional[queue_module.Queue] = None
        self._state_encode_thread: Optional[threading.Thread] = None
        self._state_encode_stream = None
        self._state_batch_encoder = None
        self._state_encode_jobs: Dict[int, "_StateEncodeJob"] = {}
        self._state_encode_failures: Dict[int, BaseException] = {}
        self._state_encode_lock = threading.Lock()
        self._state_encode_counters: Dict[str, float] = {}
        self._state_encode_last_error: Optional[BaseException] = None
        self._state_encode_backpressure = "block"

    def enable_cpu_state_cache(self) -> None:
        """Keep evicted Adam state in CPU memory for an A/B quality experiment."""

        if self._resident_blocks:
            raise RuntimeError(
                "[GPUResidentAdam] CPU state cache must be enabled before residency "
                "is initialized"
            )
        self._persistent_state_enabled = True
        self.state_mode = "resident_cpu_cache"
        self._stats["state_mode"] = self.state_mode

    def enable_state_extent(
        self,
        cache_manager,
        *,
        quantization: str = "off",
        qtile_size: int = DEFAULT_QTILE_SIZE,
        encode_queue_size: int = 32,
        encode_backpressure: str = "block",
        prefetch_bytes: Optional[int] = None,
    ) -> None:
        """Persist Adam state as a second extent of the Gaussian block.

        State follows the block through RAM and SSD: it is attached to the cache
        entry on GPU eviction and written in the same patch as the block rows.
        """
        if self._resident_blocks:
            raise RuntimeError(
                "[GPUResidentAdam] State extent must be enabled before residency "
                "is initialized"
            )
        if self._ssd_state_store is not None:
            raise RuntimeError(
                "[GPUResidentAdam] State extent cannot be combined with the legacy "
                "SSD state store"
            )
        self._persistent_state_enabled = True
        self.state_mode = "resident_ssd_cache"
        self._state_extent_enabled = True
        self._state_extent_cache = cache_manager
        # Paired extents follow the Gaussian payload. Only the separate CPU
        # state LRU needs presence notifications. Keep the encode barriers.
        self._gaussian_cache = cache_manager
        self._state_prefetch_bytes = prefetch_bytes
        quantization = str(quantization).lower()
        if quantization not in {"off", "int8"}:
            raise ValueError(
                f"unsupported state quantization {quantization!r}; expected off or int8"
            )
        if quantization == "int8":
            from storage.state_fixed_codebook import get_fixed_profile
            if int(qtile_size) not in SUPPORTED_QTILE_SIZES:
                raise ValueError("fixed INT8 state quantization requires tile size 512 or 2048")
            if self.device.type == "cuda" and (triton is None or self.block_size > 4096):
                raise ValueError("GPU INT8 state quantization requires Triton and block size <=4096")
            self._state_fixed_profile = get_fixed_profile()
        self._state_quantization = quantization
        self._state_quant_tile_size = int(qtile_size)
        if not 1 <= self._state_quant_tile_size <= 0xFFFF:
            raise ValueError(
                "state quantization tile size must be in [1, 65535]"
            )
        enable_prefetch = getattr(cache_manager, "enable_state_prefetch", None)
        if callable(enable_prefetch):
            enable_prefetch(True)
        self._stats["state_mode"] = self.state_mode
        self._stats["state_storage"] = "patch_extent"
        self._stats["state_quantization"] = self._state_quantization
        if self._state_quantization != "off":
            self._start_state_encode_worker(
                queue_size=encode_queue_size,
                backpressure=encode_backpressure,
            )
        if self._use_batch_state_decoding():
            # Creating the manager starts a CPU worker only. The lazy factory
            # is first invoked after the admission gate or by foreground demand.
            factory = lambda: self._get_state_batch_decoder()
            factory.existing = lambda: self._state_batch_decoder
            self._state_prefetch_manager = StatePrefetchManager(
                fetch=self._state_extent_cache.state_prefetch,
                hold_reads=getattr(self._state_extent_cache, "hold_state_reads", None),
                wait_encode=self.wait_for_state_encode,
                stamp=self._state_prefetch_stamp, decoder=factory,
                batch_size=MAX_SNAPSHOT_BLOCKS,
            )

    def _use_batch_state_decoding(self):
        return (self.device.type == "cuda"
                and triton is not None and self._state_quantization == "int8"
                and self.block_size <= 4096
                and self._state_quant_tile_size in SUPPORTED_QTILE_SIZES)

    def _get_state_batch_decoder(self):
        with self._state_decoder_lock:
            if self._state_batch_decoder is None:
                from storage.state_dequantization_triton_batch import BatchStateDecoder
                kwargs = {"max_batch_size": MAX_SNAPSHOT_BLOCKS}
                if self._state_prefetch_bytes is not None:
                    kwargs["prefetch_bytes"] = self._state_prefetch_bytes
                self._state_batch_decoder = BatchStateDecoder(device=self.device, **kwargs)
            return self._state_batch_decoder

    def _state_prefetch_stamp(self, block_id):
        with self._state_generation_lock:
            if int(block_id) in self._prefetch_resident:
                return None
            owner = (int(self._state_block_owner[int(block_id)])
                     if self._state_block_owner is not None else self._state_owner_rank)
            if self._state_owner_rank is not None and owner != self._state_owner_rank:
                return None
            return (self._state_generations.get(int(block_id), 0), owner,
                    int(self._state_versions.get(int(block_id), 0)))

    def request_state_prefetch(self, target_iteration, predicted, current_plan_resident,
                               *, current_iteration=None):
        manager = self._state_prefetch_manager
        if manager is not None:
            # From the first planned request, this worker owns state reads.
            # The parameter hint follows the request. Unplanned optimizers
            # retain paired prefetch, and demand still fills missing tickets.
            cache = self._state_extent_cache
            if getattr(cache, "state_prefetch_enabled", False):
                cache.enable_state_prefetch(False)
            manager.request(target_iteration, predicted, current_plan_resident,
                            int(target_iteration) - self.batch_size
                            if current_iteration is None else current_iteration)

    def reconcile_state_prefetch(self, target_iteration, actual_resident, current_plan_resident):
        manager = self._state_prefetch_manager
        if manager is not None:
            manager.reconcile(target_iteration, actual_resident, current_plan_resident)

    def state_prefetch_admission_ready(self, current_iteration):
        if self._state_prefetch_manager is not None:
            self._state_prefetch_manager.admission_ready(current_iteration)

    def drain_state_prefetch(self):
        self._finish_deferred_state_restores()
        if self._state_prefetch_manager is not None:
            self._state_prefetch_manager.drain()
        elif self._state_batch_decoder is not None:
            self._state_batch_decoder.drain()

    def take_state_prefetch_metrics(self, target_iteration=None):
        if self._state_prefetch_manager is not None:
            return self._state_prefetch_manager.snapshot(target_iteration)
        return {} if target_iteration is None else empty_metrics()

    def drain_state_prefetch_timeline_events(self):
        events = (self._state_prefetch_manager.drain_events()
                  if self._state_prefetch_manager is not None else [])
        with self._state_encode_lock:
            events.extend(self._state_transfer_events)
            self._state_transfer_events = []
        return events

    def state_prefetch_runtime_status(self):
        self._finish_deferred_state_restores()
        manager = self._state_prefetch_manager
        status = dict(worker_alive=False, worker_active=False, pending_requests=0,
                      cached_tickets=0, claimed_uploads=0, decoder_initialized=False)
        if manager is not None:
            with manager.cv:
                status.update(worker_alive=manager.thread.is_alive(), worker_active=manager.active,
                    pending_requests=len(manager.requests), cached_tickets=len(manager.tickets),
                    claimed_uploads=len(manager.upload_refs))
        if self._state_batch_decoder is not None:
            status["decoder_initialized"] = True
            status.update(self._state_batch_decoder.stats_snapshot())
        status["snapshot_backend"] = self._state_snapshot_backend
        status["state_batch_blocks"] = MAX_SNAPSHOT_BLOCKS
        status["staging_pool_initialized"] = self._state_staging_pool is not None
        if self._state_staging_pool is not None:
            status.update(self._state_staging_pool.stats_snapshot())
        return status

    def _start_state_encode_worker(self, *, queue_size: int, backpressure: str) -> None:
        if self._state_encode_queue is not None:
            return
        backpressure = str(backpressure).lower()
        if backpressure not in {"block", "sync"}:
            raise ValueError(
                f"unsupported state encode backpressure {backpressure!r}; "
                "expected block or sync"
            )
        self._state_encode_backpressure = backpressure
        queue = queue_module.Queue(maxsize=max(1, int(queue_size)))
        self._state_encode_queue = queue
        self._stats["encode_queue_capacity"] = int(queue.maxsize)
        if self.device.type == "cuda":
            self._state_encode_stream = torch.cuda.Stream(device=self.device)
        worker = threading.Thread(
            target=self._state_encode_worker,
            name="state-encode",
            daemon=True,
        )
        self._state_encode_thread = worker
        worker.start()
        register_barrier = getattr(
            self._state_extent_cache, "register_state_flush_barrier", None
        )
        if callable(register_barrier):
            register_barrier(self.wait_for_state_encode)
        register_pending = getattr(
            self._state_extent_cache, "register_state_pending_predicate", None
        )
        if callable(register_pending):
            register_pending(self.has_pending_state_encode)

    def has_pending_state_encode(self, block_id: int) -> bool:
        """True while an eviction's state for ``block_id`` is still encoding."""

        with self._state_encode_lock:
            return (
                int(block_id) in self._state_encode_jobs
                or int(block_id) in self._state_encode_failures
            )

    def _get_state_batch_encoder(self):
        if self._state_batch_encoder is None:
            from storage.state_quantization_triton_batch import BatchStateEncoder

            self._state_batch_encoder = BatchStateEncoder(
                self.device, max_batch_size=8, max_inflight=2,
                qtile_size=self._state_quant_tile_size,
            )
        return self._state_batch_encoder

    def _state_encode_worker(self) -> None:
        queue = self._state_encode_queue
        if queue is None:
            return
        inflight = []
        stopping = False

        def finish_oldest():
            jobs, pending, start = inflight.pop(0)
            try:
                payloads = pending.finish()
                for job in jobs:
                    self._retire_snapshot_job(job, complete=True)
                if len(payloads) != len(jobs):
                    raise RuntimeError("state batch encoder returned the wrong payload count")
                self._record_state_d2h_completion(jobs, pending, payloads, start)
                encode_ms = (time.perf_counter() - start) * 1000.0 / len(jobs)
                for job, payload in zip(jobs, payloads):
                    try:
                        self._attach_encode_job(job, payload, encode_ms)
                    except BaseException as error:
                        self._record_encode_failure(job, error)
            except BaseException as error:
                for job in jobs:
                    self._record_encode_failure(job, error)
            finally:
                for _ in jobs:
                    queue.task_done()

        while not stopping or inflight:
            # Poll every batch to submit exact-length D2H as soon as its length
            # sidecar is ready, even when an older batch cannot attach yet.
            for jobs, pending, _ in inflight:
                try:
                    pending.poll()
                except BaseException:
                    # finish() owns error reporting and workspace retirement.
                    pass
            if len(inflight) == 2 or stopping:
                finish_oldest()
                continue

            if inflight:
                try:
                    # Launch an available next batch before spending CPU
                    # time materializing the previous batch's bytes.
                    job = queue.get_nowait()
                except queue_module.Empty:
                    # Never wait to fill a tail batch or delay its sidecar
                    # polling with a queue timeout. finish() drives its D2H.
                    finish_oldest()
                    continue
            else:
                job = queue.get()
            if job is None:
                queue.task_done()
                stopping = True
                continue
            if not self._claim_state_encode_job(job):
                queue.task_done()
                continue
            batch_gate = getattr(job, "_batch_gate", None)
            if batch_gate is not None and not batch_gate.is_set():
                batch_gate.wait(timeout=0.001)
            jobs = [job]
            for _ in range(7):
                try:
                    job = queue.get_nowait()
                except queue_module.Empty:
                    break
                if job is None:
                    queue.task_done()
                    stopping = True
                    break
                if not self._claim_state_encode_job(job):
                    queue.task_done()
                    continue
                jobs.append(job)

            # Legacy jobs retain their codec/layout. Drain earlier async work
            # before attaching them, including mixed partial-block batches.
            offset = 0
            while offset < len(jobs):
                if jobs[offset].layout != "group_major":
                    while inflight:
                        finish_oldest()
                    self._run_encode_job(jobs[offset], stream=self._state_encode_stream)
                    queue.task_done()
                    offset += 1
                    continue
                end = offset + 1
                while end < len(jobs) and jobs[end].layout == "group_major":
                    end += 1
                batch = jobs[offset:end]
                if len(inflight) == 2:
                    finish_oldest()
                start = time.perf_counter()
                try:
                    pending = self._submit_state_encode_jobs(batch)
                    inflight.append((batch, pending, start))
                except BaseException as error:
                    for job in batch:
                        self._record_encode_failure(job, error)
                        queue.task_done()
                offset = end

    def _attach_encode_job(
        self, job: "_StateEncodeJob", payload: StatePayload, encode_ms: float
    ) -> None:
        self._state_extent_cache.attach_block_state(
            job.block_id, payload, step=job.step, state_version=job.version
        )
        self._record_encode_completion(payload, encode_ms)
        with self._state_encode_lock:
            if self._state_encode_jobs.get(job.block_id) is job:
                self._state_encode_jobs.pop(job.block_id, None)
        # A ready CUDA event is insufficient: bytes and cache attach must both
        # precede completion, re-admission, flush and checkpoint barriers.
        job.done.set()

    def _submit_state_encode_jobs(self, jobs):
        encoder = self._get_state_batch_encoder()
        leased = all(job.staging_lease is not None for job in jobs)
        if leased:
            # Worker batches can span different pool control groups.
            for job in jobs:
                lease = job.staging_lease
                lease.pool.validate_leased_batch([lease], [job.row_count])
        submit = encoder._submit_leased if leased else encoder.submit
        return submit([job.staging for job in jobs],
                      [job.row_count for job in jobs], [job.ready for job in jobs])

    def _run_encode_job(self, job: "_StateEncodeJob", *, stream=None) -> None:
        """Encode one job; every exit path completes ``job`` exactly once."""

        try:
            if not self._claim_state_encode_job(job):
                return
            start = time.perf_counter()
            if job.layout == "group_major":
                pending = self._submit_state_encode_jobs([job])
                payloads = pending.finish()
                self._record_state_d2h_completion([job], pending, payloads, start)
                payload = payloads[0]
            elif stream is not None and job.ready is not None:
                stream.wait_event(job.ready)
                job.staging.record_stream(stream)
                with torch.cuda.stream(stream):
                    payload = encode_state(
                        job.staging,
                        quantization=self._state_quantization,
                        qtile_size=self._state_quant_tile_size,
                    )
            else:
                if job.ready is not None:
                    job.ready.synchronize()
                payload = encode_state(
                    job.staging,
                    quantization=self._state_quantization,
                    qtile_size=self._state_quant_tile_size,
                )
            encode_ms = (time.perf_counter() - start) * 1000.0
            self._retire_snapshot_job(job, complete=True)
            self._attach_encode_job(job, payload, encode_ms)
        except BaseException as error:  # pragma: no cover - surfaced on wait
            self._record_encode_failure(job, error)
            return

    def _record_encode_failure(
        self, job: "_StateEncodeJob", error: BaseException
    ) -> None:
        self._retire_snapshot_job(job, error=error)
        job.error = error
        with self._state_encode_lock:
            if self._state_encode_last_error is None:
                self._state_encode_last_error = error
            self._state_encode_failures.setdefault(job.block_id, error)
            self._state_encode_counters["encode_errors"] = (
                self._state_encode_counters.get("encode_errors", 0) + 1
            )
            # Keep the failed job registered so admission and flush raise on it
            # instead of silently cold-starting the block.
            self._state_encode_jobs.setdefault(job.block_id, job)
        job.done.set()

    def _record_encode_completion(self, payload: StatePayload, encode_ms: float) -> None:
        with self._state_encode_lock:
            counters = self._state_encode_counters
            counters["state_encode_ms"] = counters.get("state_encode_ms", 0.0) + encode_ms
            counters["state_quantized_bytes"] = (
                counters.get("state_quantized_bytes", 0) + int(payload.compressed_size)
            )
            counters["state_raw_bytes"] = (
                counters.get("state_raw_bytes", 0) + int(payload.raw_size)
            )
            counters["state_zero_tiles"] = (
                counters.get("state_zero_tiles", 0) + int(payload.zero_tiles)
            )
            counters["state_sparse_tiles"] = (
                counters.get("state_sparse_tiles", 0) + int(payload.sparse_tiles)
            )
            counters["state_fp16_fallback_tiles"] = (
                counters.get("state_fp16_fallback_tiles", 0)
                + int(payload.fp16_fallback_tiles)
            )
            counters["state_fp32_fallback_tiles"] = (
                counters.get("state_fp32_fallback_tiles", 0)
                + int(payload.fp32_fallback_tiles)
            )
            counters["encode_blocks"] = counters.get("encode_blocks", 0) + 1
            queue = self._state_encode_queue
            if queue is not None:
                counters["encode_queue_peak"] = max(
                    counters.get("encode_queue_peak", 0), int(queue.qsize())
                )

    def _snapshot_slot_flat(self, block_id: int, slot: int):
        self._finish_deferred_state_restores()
        row_count = int(self._slot_row_counts[slot])
        if row_count <= 0 or row_count > self.block_size:
            raise RuntimeError(
                f"[GPUResidentAdam] invalid state row count for block {block_id}: {row_count}"
            )
        avg_cols = torch.empty(
            (row_count, self.TOTAL_WIDTH), dtype=torch.float32, device="cpu"
        )
        sq_cols = torch.empty(
            (row_count, self.TOTAL_WIDTH), dtype=torch.float32, device="cpu"
        )
        offset = 0
        for name, _, width, _ in self.COMPONENT_SPECS:
            avg_view = self._exp_avg[name].view(
                self._allocated_slots, self.block_size, width
            )
            sq_view = self._exp_avg_sq[name].view(
                self._allocated_slots, self.block_size, width
            )
            avg_cols[:, offset:offset + width] = avg_view[slot, :row_count].detach().cpu()
            sq_cols[:, offset:offset + width] = sq_view[slot, :row_count].detach().cpu()
            offset += width
        flat = torch.cat((avg_cols, sq_cols), dim=1).contiguous()
        return flat, int(self._slot_steps[slot])

    @timed_phase('wall_state_evict_snapshot_ms')
    def _snapshot_slot_payload(self, block_id: int, slot: int):
        """Snapshot state, quantizing on the source device when enabled."""
        self._finish_deferred_state_restores()
        if self._state_quantization == "off":
            return self._snapshot_slot_flat(block_id, slot)
        row_count = int(self._slot_row_counts[slot])
        if row_count <= 0 or row_count > self.block_size:
            raise RuntimeError(
                f"[GPUResidentAdam] invalid state row count for block {block_id}: {row_count}"
            )
        avg_cols = torch.empty(
            (row_count, self.TOTAL_WIDTH), dtype=torch.float32, device=self.device
        )
        sq_cols = torch.empty(
            (row_count, self.TOTAL_WIDTH), dtype=torch.float32, device=self.device
        )
        offset = 0
        for name, _, width, _ in self.COMPONENT_SPECS:
            avg_view = self._exp_avg[name].view(
                self._allocated_slots, self.block_size, width
            )
            sq_view = self._exp_avg_sq[name].view(
                self._allocated_slots, self.block_size, width
            )
            avg_cols[:, offset : offset + width].copy_(avg_view[slot, :row_count])
            sq_cols[:, offset : offset + width].copy_(sq_view[slot, :row_count])
            offset += width
        flat = torch.cat((avg_cols, sq_cols), dim=1).contiguous()
        payload = encode_state(
            flat,
            quantization=self._state_quantization,
            qtile_size=self._state_quant_tile_size,
        )
        return payload, int(self._slot_steps[slot])

    def _snapshot_slot_staging(
        self, block_id: int, slot: int, row_count: int
    ) -> Tuple[torch.Tensor, Optional[torch.cuda.Event]]:
        """Copy one slot into an independent GPU buffer for background encoding."""

        if self._use_batch_state_encoding(row_count):
            from storage.state_quantization_triton_batch import snapshot_group_major

            views = [
                states[name].view(self._allocated_slots, self.block_size, width)[
                    slot, :row_count
                ]
                for states in (self._exp_avg, self._exp_avg_sq)
                for name, _, width, _ in self.COMPONENT_SPECS
            ]
            staging = snapshot_group_major(views, row_count)
            ready = torch.cuda.Event()
            ready.record(torch.cuda.current_stream(self.device))
            return staging, ready

        staging = torch.empty(
            (row_count, self.TOTAL_WIDTH * 2),
            dtype=torch.float32,
            device=self.device,
        )
        offset = 0
        for name, _, width, _ in self.COMPONENT_SPECS:
            avg_view = self._exp_avg[name].view(
                self._allocated_slots, self.block_size, width
            )
            sq_view = self._exp_avg_sq[name].view(
                self._allocated_slots, self.block_size, width
            )
            staging[:, offset : offset + width].copy_(avg_view[slot, :row_count])
            staging[
                :, self.TOTAL_WIDTH + offset : self.TOTAL_WIDTH + offset + width
            ].copy_(sq_view[slot, :row_count])
            offset += width
        ready = None
        if self.device.type == "cuda":
            ready = torch.cuda.Event()
            ready.record(torch.cuda.current_stream(self.device))
        return staging, ready

    def _use_batch_state_encoding(self, row_count: int) -> bool:
        if (
            self.device.type != "cuda"
            or self._state_quantization != "int8"
            or self._state_quant_tile_size not in SUPPORTED_QTILE_SIZES
            or not 0 < row_count <= 4096
        ):
            return False
        from storage.state_quantization_triton_batch import supports_batch

        return supports_batch(self.device, row_count, self._state_quant_tile_size)

    def _state_block_versions(self, block_ids) -> List[int]:
        """Use the outgoing GPU versions even if the RAM commit is still queued."""

        cache = self._state_extent_cache
        snapshot_versions = getattr(cache, "extent_snapshot_versions", None)
        if callable(snapshot_versions):
            return snapshot_versions(block_ids)
        versions = getattr(cache, "block_versions", None)
        if not isinstance(versions, dict):
            return [0 for _ in block_ids]
        lock = getattr(cache, "state_payloads_lock", None)
        with lock if lock is not None else nullcontext():
            return [int(versions.get(int(block_id), 0)) for block_id in block_ids]


    def _get_state_staging_pool(self):
        if self._state_staging_pool is None:
            from storage.state_staging_pool import StateStagingPool
            queue = self._state_encode_queue
            self._state_staging_pool = StateStagingPool(self.device,
                min(self.block_size, 4096), queue_capacity=queue.maxsize if queue is not None else 0,
                batch_size=MAX_SNAPSHOT_BLOCKS)
        return self._state_staging_pool

    def _retire_snapshot_job(self, job, *, complete=False, error=None):
        with job.ownership_lock:
            lease = job.staging_lease
            if lease is not None and not lease.retired:
                if complete:
                    retiring = diag.start() if diag.active and diag.sampled() else 0
                    lease.pool.retire(lease, known_complete=True)
                    if retiring:
                        diag.end("snapshot.retire_sample", retiring, origin=job.source_iteration)
                    job.staging = None
                elif error is not None:
                    lease.pool.quarantine(lease, error)
            if complete:
                job.snapshot_control = None
                job.ownership = "completed"

    def _claim_state_encode_job(self, job):
        with job.ownership_lock:
            if job.ownership in {"unknown", "aborted"} or job.error is not None:
                return False
            job.ownership = "inline_active" if job.ownership in {"inline", "inline_active"} else "worker"
            return True

    def _abort_state_encode_enqueue(self, job, error):
        """Retire only producer-owned inputs; ambiguous handoffs are quarantined.

        A put can commit before raising (including asynchronous interruption),
        and telemetry after a successful put can also fail. Neither proves
        that the encoder has stopped reading the input snapshot.
        """
        with self._state_encode_lock:
            if self._state_encode_last_error is None:
                self._state_encode_last_error = error
        with job.ownership_lock:
            if job.ownership in {"queue", "worker", "completed"}:
                return
            if job.ownership in {"unknown", "aborted"}:
                return
            if job.ownership in {"handoff", "inline", "inline_active"}:
                job.ownership = "unknown"
            else:
                job.ownership = "aborted"
                lease = job.staging_lease
                if lease is not None:
                    lease.pool.retire(lease, completion_event=job.ready,
                                      known_complete=job.ready is None)
                    job.staging = None
                    job.snapshot_control = None
            self._record_encode_failure(job, error)

    def _submit_state_encode_batch(self, specs):
        """Snapshot one immutable group before any enqueue."""
        # One producer owns at most one staging group outside the queue.
        # The worker never takes this lock or the optimizer state lock.
        with diag.lock(self._state_snapshot_producer_lock, "snapshot.producer"):
            return self._submit_state_encode_batch_impl(specs)

    @timed_phase('wall_state_evict_snapshot_ms')
    def _submit_state_encode_batch_impl(self, specs):
        from storage.state_quantization_triton_batch import _snapshot_leased_batch
        specs = tuple((int(b), int(s), int(r)) for b, s, r in specs)
        if not 1 <= len(specs) <= MAX_SNAPSHOT_BLOCKS:
            raise ValueError(f"snapshot batch must contain 1..{MAX_SNAPSHOT_BLOCKS} blocks")
        versions = self._state_block_versions(b for b, _, _ in specs)
        setup = diag.start()
        jobs = [_StateEncodeJob(b, r, int(self._slot_steps[s]), version, None,
                               source_iteration=getattr(self, '_state_encode_source_iteration', -1))
                for (b, s, r), version in zip(specs, versions)]
        batch_gate = threading.Event() if len(jobs) > 1 else None
        for job in jobs:
            job._batch_gate = batch_gate
        try:
            started = time.perf_counter()
            result = None
            try:
                pool = self._get_state_staging_pool()
                diag.end("snapshot.jobs", setup, items=len(specs))
                with phase('wall_state_evict_lease_wait_ms'):
                    leases = pool.acquire_many(len(specs))
                for job, lease in zip(jobs, leases):
                    job.staging_lease = lease
                trusted_batch = pool.validate_leased_batch(leases, [r for _, _, r in specs])
                result = _snapshot_leased_batch(self._get_resident_state_descriptor(),
                                                trusted_batch, [s for _, s, _ in specs])
                for job, (_, slot, _), output in zip(jobs, specs, result.outputs):
                    job.staging, job.ready = output, result.ready
                    job.layout, job.snapshot_control = "group_major", result.control
            except BaseException as error:
                for job in jobs:
                    lease = job.staging_lease
                    if lease is not None and result is not None:
                        lease.pool.retire(lease, completion_event=result.ready,
                                          known_complete=result.ready is None)
                        job.staging = None
                        job.snapshot_control = None
                    self._record_encode_failure(job, error)
                raise
            snapshot_ms = (time.perf_counter() - started) * 1000.0
            backpressure_ms = 0.0
            # All copies from this batch will report bytes on completion.
            self._mark_async_state_d2h()
            enqueue = diag.start()
            for index, job in enumerate(jobs):
                try:
                    backpressure_ms += self._enqueue_state_encode_job(job)
                except BaseException as error:
                    for remaining in jobs[index:]:
                        self._abort_state_encode_enqueue(remaining, error)
                    raise
            if enqueue:
                depth = self._state_encode_counters.get("encode_queue_depth", 0)
                diag.end("snapshot.enqueue", enqueue, items=depth, span=True)
            return snapshot_ms, backpressure_ms
        finally:
            if batch_gate is not None:
                batch_gate.set()

    @timed_phase('wall_state_evict_snapshot_ms')
    def _submit_state_encode(
        self,
        block_id: int,
        slot: int,
        row_count: int,
    ) -> Tuple[float, float]:
        """Snapshot a slot and hand its encode to the bounded worker queue.

        Returns ``(snapshot_ms, backpressure_ms)`` so the caller can keep the
        staging copy and the queue wait on separate timers.
        """

        block_id = int(block_id)
        if self._use_batch_state_encoding(int(row_count)):
            return self._submit_state_encode_batch([(block_id, slot, row_count)])
        job = _StateEncodeJob(
            block_id=block_id,
            row_count=int(row_count),
            step=int(self._slot_steps[slot]),
            version=self._state_block_versions((block_id,))[0],
            staging=None,
            source_iteration=getattr(self, '_state_encode_source_iteration', -1),
        )
        snapshot_start = time.perf_counter()
        job.staging, job.ready = self._snapshot_slot_staging(block_id, slot, row_count)
        job.layout = "group_major" if job.staging.ndim == 1 else "aos"
        snapshot_ms = (time.perf_counter() - snapshot_start) * 1000.0

        self._mark_async_state_d2h()
        return snapshot_ms, self._enqueue_state_encode_job(job)

    def _enqueue_state_encode_job(self, job):
        """Keep the original per-job queue accounting and FIFO backpressure."""

        try:
            return self._enqueue_state_encode_job_impl(job)
        except BaseException as error:
            self._abort_state_encode_enqueue(job, error)
            raise

    def _enqueue_state_encode_job_impl(self, job):

        queue = self._state_encode_queue
        with self._state_encode_lock:
            self._state_encode_jobs[job.block_id] = job
        if queue is None:
            with job.ownership_lock:
                job.ownership = "inline"
            self._run_encode_job(job)
            return 0.0
        submit_start = time.perf_counter()
        backpressure_ms = 0.0
        try:
            with job.ownership_lock:
                job.ownership = "handoff"
            queue.put_nowait(job)
        except queue_module.Full:
            batch_gate = getattr(job, "_batch_gate", None)
            if batch_gate is not None:
                batch_gate.set()
            # queue.Full is raised before insertion by the standard Queue.
            with job.ownership_lock:
                job.ownership = "producer"
            if self._state_encode_backpressure == "block":
                with job.ownership_lock:
                    job.ownership = "handoff"
                blocked = diag.start()
                queue.put(job)
                diag.end("snapshot.queue_full", blocked, span=True)
                backpressure_ms = (time.perf_counter() - submit_start) * 1000.0
            else:
                # Encode inline, but only once every older job has attached so
                # a superseded payload can never overwrite this one.
                queue.join()
                backpressure_ms = (time.perf_counter() - submit_start) * 1000.0
                with self._state_encode_lock:
                    self._state_encode_counters["encode_sync_fallbacks"] = (
                        self._state_encode_counters.get("encode_sync_fallbacks", 0) + 1
                    )
                with job.ownership_lock:
                    job.ownership = "inline"
                self._run_encode_job(job)
        with job.ownership_lock:
            if job.ownership == "handoff":
                job.ownership = "queue"
        with self._state_encode_lock:
            depth = int(queue.qsize())
            self._state_encode_counters["encode_queue_depth"] = depth
            self._state_encode_counters["encode_queue_peak"] = max(
                self._state_encode_counters.get("encode_queue_peak", 0), depth
            )
        return backpressure_ms

    def wait_for_state_encode(self, block_ids: Iterable[int]) -> float:
        """Block until every pending encode for ``block_ids`` has attached.

        Returns the accrued wait in milliseconds.  Also used as the cache's
        flush barrier so a patch write never misses state that is still being
        encoded.
        """

        block_ids = [int(block_id) for block_id in block_ids]
        waited_ms = 0.0
        while True:
            with self._state_encode_lock:
                pending = [
                    (block_id, self._state_encode_jobs[block_id])
                    for block_id in block_ids
                    if block_id in self._state_encode_jobs
                ]
                failures = [
                    (block_id, self._state_encode_failures[block_id])
                    for block_id in block_ids
                    if block_id in self._state_encode_failures
                ]
            if failures:
                block_id, error = failures[0]
                raise RuntimeError(
                    f"[GPUResidentAdam] background state encode failed for block "
                    f"{block_id}: {error}"
                ) from error
            if not pending:
                return waited_ms
            for block_id, job in pending:
                start = time.perf_counter()
                job.done.wait()
                waited_ms += (time.perf_counter() - start) * 1000.0
                if job.error is not None:
                    raise RuntimeError(
                        f"[GPUResidentAdam] background state encode failed for block "
                        f"{block_id}: {job.error}"
                    ) from job.error
            # A newer eviction may have replaced a job while its caller was
            # waiting. Recheck the registry before releasing the barrier.

    def _drain_state_encode_queue(self) -> None:
        queue = self._state_encode_queue
        if queue is not None:
            queue.join()
        pool_error = None
        if self._state_staging_pool is not None:
            try:
                self._state_staging_pool.drain()
            except BaseException as error:
                pool_error = error
        with self._state_encode_lock:
            error = self._state_encode_last_error
        if error is not None:
            raise RuntimeError(
                f"[GPUResidentAdam] background state encode failed: {error}"
            ) from error
        if pool_error is not None:
            raise pool_error

    def _stop_state_encode_worker(self) -> None:
        queue = self._state_encode_queue
        worker = self._state_encode_thread
        self._state_encode_queue = None
        self._state_encode_thread = None
        if queue is None:
            return
        try:
            queue.put_nowait(None)
        except queue_module.Full:
            queue.put(None)
        if worker is not None:
            worker.join(timeout=120.0)
        with self._state_encode_lock:
            self._state_encode_jobs.clear()

    def _restore_slot_flat(self, block_id: int, slot: int, flat, row_count: int) -> None:
        if not torch.is_tensor(flat):
            flat = torch.as_tensor(flat, dtype=torch.float32)
        expected = int(row_count) * self.TOTAL_WIDTH * 2
        if flat.numel() != expected:
            raise RuntimeError(
                f"[GPUResidentAdam] state payload for block {block_id} has "
                f"{flat.numel()} floats; expected {expected}"
            )
        if self.device.type == 'cuda' and flat.device.type == 'cpu':
            self._add_transfer_bytes('xfer_state_admit_h2d_bytes', flat.nbytes)
        flat = flat.reshape(int(row_count), self.TOTAL_WIDTH * 2)
        offset = 0
        for name, _, width, _ in self.COMPONENT_SPECS:
            avg_view = self._exp_avg[name].view(
                self._allocated_slots, self.block_size, width
            )
            sq_view = self._exp_avg_sq[name].view(
                self._allocated_slots, self.block_size, width
            )
            avg_view[slot, :row_count].copy_(
                flat[:, offset:offset + width], non_blocking=False
            )
            sq_view[slot, :row_count].copy_(
                flat[:, self.TOTAL_WIDTH + offset:self.TOTAL_WIDTH + offset + width],
                non_blocking=False,
            )
            offset += width

    def _restore_slot_payload(self, block_id: int, slot: int, payload, row_count: int) -> None:
        if isinstance(payload, StatePayload):
            flat = decode_state(payload, device=self.device)
            if self.device.type == 'cuda':
                # Fallback decoder builds FP32 state on CPU, then uploads it.
                self._add_transfer_bytes('xfer_state_admit_h2d_bytes', flat.nbytes)
        else:
            flat = payload
            if not torch.is_tensor(flat):
                flat = torch.as_tensor(flat, dtype=torch.float32, device=self.device)
        self._restore_slot_flat(block_id, slot, flat, row_count)

    def enable_ssd_state_cache(
        self,
        state_dir: str,
        *,
        resume_manifest: Optional[str] = None,
        allow_cold_start: bool = True,
    ) -> None:
        """Enable the CPU Adam tier with SSD as its Gaussian-cache backing tier."""

        if self._resident_blocks:
            raise RuntimeError(
                "[GPUResidentAdam] SSD state cache must be enabled before residency "
                "is initialized"
            )
        if self._ssd_state_store is not None:
            raise RuntimeError("[GPUResidentAdam] SSD state cache is already enabled")
        self._persistent_state_enabled = True
        self.state_mode = "resident_ssd_cache"
        self._ssd_state_store = SSDOptimizerStateStore(
            state_dir,
            reset=resume_manifest is None,
            allow_cold_start=allow_cold_start,
            component_widths={name: width for name, _, width, _ in self.COMPONENT_SPECS},
        )
        if resume_manifest:
            try:
                self._ssd_state_store.import_checkpoint(resume_manifest)
            except Exception as error:
                if not allow_cold_start:
                    raise
                self._ssd_state_store.close()
                self._ssd_state_store = SSDOptimizerStateStore(
                    state_dir,
                    reset=True,
                    allow_cold_start=allow_cold_start,
                    component_widths={
                        name: width for name, _, width, _ in self.COMPONENT_SPECS
                    },
                )
                self._ssd_state_store.record_warning()
                print(
                    "[GPUResidentAdam] WARNING: optimizer SSD state manifest could not "
                    f"be loaded; using cold-start: {error}"
                )
        self._stats["state_mode"] = self.state_mode

    def bind_block_owner(self, block_owner, owner_rank: int) -> None:
        """Restrict distributed SSD state admission to the fixed owner rank."""

        static = isinstance(block_owner, np.ndarray) and not block_owner.flags.writeable
        owner = (torch.tensor(block_owner, dtype=torch.int64, device="cpu") if static
                 else torch.as_tensor(block_owner, dtype=torch.int64, device="cpu")).flatten()
        if owner.numel() == 0:
            raise ValueError("[GPUResidentAdam] block_owner must not be empty")
        self._state_block_owner = owner
        self._state_owner_source = block_owner if static else None
        self._state_owner_rank = int(owner_rank)
        self._stats["state_owner_rank"] = int(owner_rank)

    def _validate_state_ownership(self, block_ids) -> None:
        if self.state_mode != "resident_ssd_cache" or self._state_block_owner is None:
            return
        invalid = []
        owner = self._state_block_owner
        for raw_block_id in block_ids:
            block_id = int(raw_block_id)
            if (
                block_id < 0
                or block_id >= int(owner.numel())
                or int(owner[block_id].item()) != int(self._state_owner_rank)
            ):
                invalid.append(block_id)
        if invalid:
            self._stats["owner_violations"] += len(invalid)
            raise RuntimeError(
                "[GPUResidentAdam] resident_ssd_cache received non-owner blocks "
                f"on rank {self._state_owner_rank}: {invalid[:8]}"
            )

    def bind_gaussian_cache(self, cache_manager) -> None:
        """Bind state residency to the Gaussian CPU cache lifecycle."""

        self._gaussian_cache = cache_manager
        if self._state_extent_enabled:
            return
        register_eviction = getattr(cache_manager, "register_state_eviction_listener", None)
        register_flush = getattr(cache_manager, "register_state_flush_complete_listener", None)
        register_admission = getattr(cache_manager, "register_state_admission_listener", None)
        if callable(register_eviction):
            register_eviction(self.on_cpu_block_evicted)
        if callable(register_flush):
            register_flush(self.on_cpu_block_flush_complete)
        if callable(register_admission):
            register_admission(self.on_cpu_block_available)

    def _next_state_version(self, block_id: int) -> int:
        block_id = int(block_id)
        with self._state_generation_lock:
            version = int(self._state_versions.get(block_id, 0)) + 1
            self._state_versions[block_id] = version
        return version

    def _queue_ssd_state(
        self,
        block_id: int,
        state: Dict[str, Any],
        *,
        stats: Optional[Dict[str, Any]] = None,
    ) -> None:
        if self._ssd_state_store is None:
            return
        self._ssd_state_store.save_async(
            int(block_id),
            state,
            state_version=int(self._state_versions.get(int(block_id), 0)),
        )
        (self._stats if stats is None else stats)["persistent_state_ssd_writebacks"] += 1

    def _drop_cpu_state(self, block_id: int, *, writeback: bool) -> None:
        block_id = int(block_id)
        if self._state_extent_enabled:
            # State is attached to the cached Gaussian block and written with it;
            # the legacy CPU/SSD state cache is not used in this mode.
            return
        with self._state_lock:
            if writeback and self._ssd_state_store is None:
                # A late cache callback after optimizer shutdown must not
                # discard the last in-memory copy merely because the SSD
                # worker is gone.
                return
            state = self._cpu_state_cache.pop(block_id, None)
            self._cpu_state_lru.pop(block_id, None)
            if state is not None:
                self._cpu_state_cache_bytes -= self._state_cache_entry_bytes(state)
                if writeback:
                    self._queue_ssd_state(block_id, state)

    def _put_cpu_state(self, block_id: int, state: Dict[str, Any]) -> None:
        block_id = int(block_id)
        with self._state_lock:
            previous = self._cpu_state_cache.get(block_id)
            if previous is not None:
                self._cpu_state_cache_bytes -= self._state_cache_entry_bytes(previous)
            self._cpu_state_cache[block_id] = state
            self._cpu_state_lru.pop(block_id, None)
            self._cpu_state_lru[block_id] = None
            self._cpu_state_cache_bytes += self._state_cache_entry_bytes(state)
            unavailable = block_id in self._cpu_blocks_unavailable
            if unavailable:
                self._cpu_blocks_unavailable.discard(block_id)
        if unavailable and self.state_mode == "resident_ssd_cache":
            self._drop_cpu_state(block_id, writeback=True)

    def on_cpu_block_evicted(self, block_id: int, version: int = 0) -> None:
        """Mark a clean Gaussian block absent from RAM."""

        if self._state_extent_enabled:
            return
        _ = version
        block_id = int(block_id)
        with self._state_lock:
            self._cpu_blocks_unavailable.add(block_id)
            has_state = block_id in self._cpu_state_cache
        # A clean Gaussian eviction means the CPU Adam tier has lost its
        # matching RAM anchor.  Move an already cached state to SSD now; this
        # remains asynchronous and never blocks the Gaussian eviction path.
        if has_state and self.state_mode == "resident_ssd_cache":
            self._drop_cpu_state(block_id, writeback=True)

    def on_cpu_block_available(self, block_id: int, version: int = 0) -> None:
        """Clear a prior absence mark when Gaussian data returns to RAM."""

        if self._state_extent_enabled:
            return
        _ = version
        with self._state_lock:
            self._cpu_blocks_unavailable.discard(int(block_id))

    def on_cpu_block_flush_complete(self, block_id: int, version: int = 0) -> None:
        """Move state to SSD once Gaussian RAM and flushing data are gone."""

        if self._state_extent_enabled:
            return
        _ = version
        block_id = int(block_id)
        with self._state_lock:
            self._cpu_blocks_unavailable.add(block_id)
            present = block_id in self._cpu_state_cache
        if present and self.state_mode == "resident_ssd_cache":
            self._drop_cpu_state(block_id, writeback=True)

    def _state_cache_entry_bytes(self, state: Dict[str, Any]) -> int:
        row_count = int(state["row_count"])
        return int(row_count * self._logical_state_bytes_per_row() + 8)

    @timed_phase('wall_state_evict_snapshot_ms')
    def _snapshot_slot_state(self, block_id: int, slot: int) -> Dict[str, Any]:
        self._finish_deferred_state_restores()
        row_count = int(self._slot_row_counts[slot])
        if row_count <= 0 or row_count > self.block_size:
            raise RuntimeError(
                f"[GPUResidentAdam] invalid state row count for block {block_id}: "
                f"{row_count}"
            )
        state = {
            "row_count": row_count,
            "step": int(self._slot_steps[slot]),
            "exp_avg": {},
            "exp_avg_sq": {},
        }
        for name, _, width, _ in self.COMPONENT_SPECS:
            view = self._exp_avg[name].view(
                self._allocated_slots, self.block_size, width
            )
            view_sq = self._exp_avg_sq[name].view(
                self._allocated_slots, self.block_size, width
            )
            state["exp_avg"][name] = view[slot, :row_count].detach().cpu().clone()
            state["exp_avg_sq"][name] = (
                view_sq[slot, :row_count].detach().cpu().clone()
            )
        return state

    def _restore_slot_state(self, block_id: int, slot: int, state: Dict[str, Any]) -> None:
        row_count = int(state["row_count"])
        if row_count <= 0 or row_count > self.block_size:
            raise RuntimeError(
                f"[GPUResidentAdam] invalid cached state row count for block "
                f"{block_id}: {row_count}"
            )
        for name, _, width, _ in self.COMPONENT_SPECS:
            cached_avg = state["exp_avg"].get(name)
            cached_avg_sq = state["exp_avg_sq"].get(name)
            expected_shape = (row_count, width)
            if (
                not torch.is_tensor(cached_avg)
                or not torch.is_tensor(cached_avg_sq)
                or tuple(cached_avg.shape) != expected_shape
                or tuple(cached_avg_sq.shape) != expected_shape
            ):
                raise RuntimeError(
                    f"[GPUResidentAdam] cached state shape mismatch for block "
                    f"{block_id}, component={name}"
                )
            avg_view = self._exp_avg[name].view(
                self._allocated_slots, self.block_size, width
            )
            avg_sq_view = self._exp_avg_sq[name].view(
                self._allocated_slots, self.block_size, width
            )
            if self.device.type == 'cuda':
                self._add_transfer_bytes('xfer_state_admit_h2d_bytes',
                    (cached_avg.nbytes if cached_avg.device.type == 'cpu' else 0) +
                    (cached_avg_sq.nbytes if cached_avg_sq.device.type == 'cpu' else 0))
            avg_view[slot, :row_count].copy_(cached_avg, non_blocking=False)
            avg_sq_view[slot, :row_count].copy_(cached_avg_sq, non_blocking=False)

    def _update_persistent_state_stats(self) -> None:
        if self._state_extent_enabled and self._state_extent_cache is not None:
            payload_stats = getattr(self._state_extent_cache, "state_payload_stats", None)
            if callable(payload_stats):
                count, size = payload_stats()
                self._stats["persistent_state_blocks"] = int(count)
                self._stats["persistent_state_bytes"] = int(size)
                return
            with self._state_extent_cache.state_payloads_lock:
                entries = list(self._state_extent_cache.state_payloads.values())
            self._stats["persistent_state_blocks"] = len(entries)
            self._stats["persistent_state_bytes"] = sum(
                int(value.compressed_size)
                if isinstance(value, StatePayload)
                else int(value.numel()) * int(value.element_size())
                for value, _, _ in entries
            )
            return
        cpu_blocks = len(self._cpu_state_cache)
        cpu_bytes = int(self._cpu_state_cache_bytes)
        if self._ssd_state_store is None:
            self._stats["persistent_state_blocks"] = cpu_blocks
            self._stats["persistent_state_bytes"] = cpu_bytes
            return
        stats_start = time.perf_counter()
        store_stats = self._ssd_state_store.stats()
        self._stats["persistent_state_stats_ms"] = (
            float(self._stats.get("persistent_state_stats_ms", 0.0))
            + (time.perf_counter() - stats_start) * 1000.0
        )
        self._stats["persistent_state_blocks"] = cpu_blocks + int(store_stats["blocks"])
        self._stats["persistent_state_bytes"] = cpu_bytes + int(store_stats["bytes"])
        self._stats["persistent_state_index_writes"] = int(store_stats["index_writes"])
        self._stats["persistent_state_warnings"] = int(store_stats["warnings"])

    def _physical_state_bytes(self) -> int:
        moment_bytes = self._allocated_slots * self.block_size * self.TOTAL_WIDTH * 2 * 4
        return int(moment_bytes)

    def _logical_state_bytes_per_row(self) -> int:
        return int(self.TOTAL_WIDTH * 2 * 4)

    def _update_state_stats(self) -> None:
        self._stats["resident_target_blocks"] = len(self._resident_blocks)
        self._stats["resident_state_blocks"] = int(self._logical_state_blocks)
        self._stats["resident_state_bytes"] = int(self._logical_state_bytes)
        self._stats["allocated_state_bytes"] = self._physical_state_bytes()
        self._update_persistent_state_stats()
        # Each admission starts one streak. Every resident block extends one
        # streak per committed batch, including those still open.
        self._stats["mean_resident_streak"] = self._resident_block_steps / max(1, self._resident_admissions)

    def _normalize_columns_lr(self, columns_lr) -> Dict[str, float]:
        if columns_lr is None:
            raise RuntimeError("[GPUResidentAdam] optimizer.columns_lr is required")
        if torch.is_tensor(columns_lr):
            if not (columns_lr.device.type == "cpu" and columns_lr.dtype == torch.float32
                    and columns_lr.ndim == 1):
                columns_lr = columns_lr.detach().to(device="cpu", dtype=torch.float32).flatten()
            size = columns_lr.numel()
        elif isinstance(columns_lr, (list, tuple)):
            size = len(columns_lr)
        else:
            columns_lr = torch.as_tensor(columns_lr, dtype=torch.float32).flatten()
            size = columns_lr.numel()
        if size == 6:
            indices = range(6)
        elif size == 59:
            indices = self.GROUP_COLUMN_INDICES
        else:
            raise RuntimeError(
                f"[GPUResidentAdam] Unexpected columns_lr width={size}; "
                "expected 6 grouped or 59 expanded entries"
            )
        return {
            name: float(columns_lr[index])
            for (name, _, _, _), index in zip(self.COMPONENT_SPECS, indices)
        }

    def _get_resident_state_descriptor(self, *, for_decoder: bool = False) -> "ResidentStateDescriptor":
        from storage.state_quantization_triton_batch import build_resident_state_descriptor

        key = (self._storage_version, for_decoder)
        if key not in self._resident_state_descriptors:
            # Drop old descriptors without retaining expanded storage indefinitely.
            self._resident_state_descriptors = {
                k: v for k, v in self._resident_state_descriptors.items()
                if k[0] == self._storage_version
            }
            buffers = ([self._exp_avg[n] for n, *_ in self.COMPONENT_SPECS]
                       + [self._exp_avg_sq[n] for n, *_ in self.COMPONENT_SPECS])
            self._resident_state_descriptors[key] = build_resident_state_descriptor(
                buffers, self.block_size, verify_non_overlap=for_decoder,
                owner_id=id(self), storage_version=self._storage_version)
        return self._resident_state_descriptors[key]

    def _ensure_storage(self, required_slots: int, *, state_guard=None) -> None:
        self._finish_deferred_state_restores()
        if required_slots <= self._allocated_slots:
            return
        target = max(required_slots, self.capacity_blocks, max(1, self._allocated_slots * 2))
        with self._state_read_window(state_guard) if state_guard is not None else nullcontext():
            self.drain_state_prefetch()
        old_slots = self._allocated_slots
        old_rows = old_slots * self.block_size
        new_rows = target * self.block_size

        new_exp_avg: Dict[str, torch.Tensor] = {}
        new_exp_avg_sq: Dict[str, torch.Tensor] = {}
        for name, _, width, _ in self.COMPONENT_SPECS:
            avg = torch.empty((new_rows, width), dtype=torch.float32, device=self.device)
            avg_sq = torch.empty((new_rows, width), dtype=torch.float32, device=self.device)
            if old_rows:
                avg[:old_rows].copy_(self._exp_avg[name])
                avg_sq[:old_rows].copy_(self._exp_avg_sq[name])
            new_exp_avg[name] = avg
            new_exp_avg_sq[name] = avg_sq

        bias = torch.empty((target,), dtype=torch.float32, device=self.device)
        denom = torch.empty((target,), dtype=torch.float32, device=self.device)
        if old_slots:
            bias[:old_slots].copy_(self._bias_correction1)
            denom[:old_slots].copy_(self._denom_scale)

        self._finish_state_stream()

        self._exp_avg = new_exp_avg
        self._exp_avg_sq = new_exp_avg_sq
        self._bias_correction1 = bias
        self._denom_scale = denom
        self._slot_to_block.extend([None] * (target - old_slots))
        self._slot_steps.extend([0] * (target - old_slots))
        self._slot_initialized.extend([False] * (target - old_slots))
        self._slot_row_counts.extend([0] * (target - old_slots))
        self._free_slots.extend(range(target - 1, old_slots - 1, -1))
        self._allocated_slots = target
        self._storage_version += 1

    def _clear_slots(self, slots: List[int]) -> None:
        if not slots:
            return
        slot_ids = torch.tensor(slots, dtype=torch.long, device=self.device)
        for name, _, width, _ in self.COMPONENT_SPECS:
            self._exp_avg[name].view(
                self._allocated_slots, self.block_size, width
            ).index_fill_(0, slot_ids, 0.0)
            self._exp_avg_sq[name].view(
                self._allocated_slots, self.block_size, width
            ).index_fill_(0, slot_ids, 0.0)

    def _finish_state_stream(self):
        if self.device.type == "cuda":
            event = torch.cuda.Event()
            event.record(torch.cuda.current_stream(self.device))
            event.synchronize()

    def _account_state_restore(self, work, started):
        pending, uploaded, demand_upload, target, manager = work
        if manager is None:
            return
        manager.add(target,
            state_restore_wait_ms=(time.monotonic_ns() - started) / 1e6,
            state_decode_kernel_ms=(float(pending.stats.get("decode_ms", 0.0))
                                    if uploaded is not None else 0.0),
            state_parsepack_ms=(float(uploaded.stats.get("pack_ms", 0.0))
                               if demand_upload else 0.0),
            state_h2d_ms=(float(pending.stats.get("h2d_ms", 0.0))
                + (float(uploaded.stats.get("h2d_ms", 0.0)) if demand_upload else 0.0)))
        manager.span(target, "state_restore_wait", "state-demand-host", started,
                     detail="related CUDA completion; kernel time is separate metric")

    def _wait_deferred_state_restores_on_stream(self):
        if self._pending_restore_event is not None:
            torch.cuda.current_stream(self.device).wait_event(self._pending_restore_event)

    def _poll_deferred_state_restores(self):
        """Collect completed restores without synchronizing a CUDA event."""
        with self._state_lock:
            remaining = []
            for work in self._deferred_state_restores:
                started = time.monotonic_ns()
                if work[0].poll():
                    self._account_state_restore(work, started)
                else:
                    remaining.append(work)
            self._deferred_state_restores = remaining
            if not remaining:
                self._pending_restore_event = None

    @timed_phase('wall_state_restore_drain_ms')
    def _finish_deferred_state_restores(self):
        """CPU barrier before slot reuse, host reads, checkpoint, or teardown."""
        with self._state_lock:
            try:
                while self._deferred_state_restores:
                    work = self._deferred_state_restores[0]
                    started = time.monotonic_ns()
                    work[0].finish()
                    self._account_state_restore(work, started)
                    self._deferred_state_restores.pop(0)
                if self._pending_restore_event is not None:
                    self._pending_restore_event.synchronize()
                    self._pending_restore_event = None
            except BaseException:
                self._residency_corrupted = True
                raise

    @contextmanager
    def _state_read_window(self, state_guard):
        # The foreground admission gate still protects the uncommitted slot
        # map. Don't count time waiting for I/O as time holding the state lock.
        state_guard.close()
        try:
            yield
        finally:
            state_guard.enter_context(diag.lock(self._state_lock, "restore.state"))

    def _restore_extent_incoming(self, incoming, slots, target, claimed, stats,
                                 *, state_guard, defer_restore_wait=False):
        """Validate a complete batch before its first slot write.

        GPU compressed tickets own bytes only. Slot metadata and conditional
        RAM-cache consumption follows successful submission. Pending objects
        retain all GPU leases until completion, including deferred restores.
        """
        manager = self._state_prefetch_manager
        decoder = self._get_state_batch_decoder() if self._use_batch_state_decoding() else None
        ready_events = None
        if decoder is not None and self.device.type == "cuda":
            stream_ready = torch.cuda.Event()
            stream_ready.record(torch.cuda.current_stream(self.device))
            ready_events = [stream_ready]
        restored, clears, successful_tickets = {}, [], []
        flights = []
        demand_flights, prefetch_flights = [], []
        clear_pending = None
        has_fallback_writes = False
        demand_uploads = []
        wall_start = time.perf_counter()
        excluded_ms = 0.0
        has_compressed = False
        all_claims = list(claimed.values())

        def finish_oldest(demand_only=False):
            work = (demand_flights if demand_only else flights)[0]
            started = time.monotonic_ns()
            work[0].finish()
            diag.end("restore.finish_oldest", started, target=target)
            self._account_state_restore(work, started)
            flights.remove(work)
            (demand_flights if work[2] else prefetch_flights).remove(work)

        def decoder_call(operation, name="state_restore_submit"):
            # A pool conflict is backpressure, not corrupted optimizer state.
            # Wait for already submitted CUDA work, never for worker IO/encode.
            empty_retries = 0
            while True:
                try:
                    with state_range(name, target):
                        return operation()
                except DecoderBusy:
                    busy = diag.start()
                    if flights:
                        # A prefetch flight may precede the demand arena that
                        # is actually busy. Allow every queued flight to make
                        # progress, rather than bounding this by a batch count.
                        finish_oldest()
                    else:
                        if empty_retries >= 3:
                            raise
                        empty_retries += 1
                        decoder.drain()
                    diag.end("restore.busy", busy, target=target, span=True)

        try:
            with self._state_read_window(state_guard):
                wait_ms = self.wait_for_state_encode(incoming)
                excluded_ms += wait_ms
                stats["encode_wait_ms"] = float(stats.get("encode_wait_ms", 0)) + wait_ms
                if wait_ms:
                    stats["encode_wait_blocks"] += len(incoming)
                cache = self._state_extent_cache
                peek_many = getattr(cache, "peek_block_states", None)
                peek = getattr(cache, "peek_block_state", None)
                current_records = (peek_many(incoming) if callable(peek_many) else
                    {block: peek(block) for block in incoming} if callable(peek) else {})
                disk_versions = getattr(cache, "state_disk_versions", None)
                versions = disk_versions(list(claimed)) if claimed and callable(disk_versions) else {}
                tickets, all_missing = {}, []
                for block in incoming:
                    ticket = claimed.get(block)
                    current = current_records.get(block)
                    if ticket is None:
                        all_missing.append(block)
                        continue
                    changed = current is not None and (
                            current.get("payload", current.get("tensor")) is not
                            ticket.record.get("payload", ticket.record.get("tensor"))
                            or int(current.get("step", 0)) != int(ticket.record.get("step", 0))
                            or int(current.get("version", 0)) != int(ticket.record.get("version", 0)))
                    if changed or (current is None and block in versions
                                   and ticket.record.get("version") != versions[block]):
                        manager.release([ticket])
                        all_claims.remove(ticket)
                        manager.add(target, state_prefetch_stale=1, state_prefetch_misses=1)
                        all_missing.append(block)
                    else:
                        tickets[block] = ticket
                started = time.monotonic_ns()
                with state_range("state_demand_fetch", target):
                    records = cache.state_prefetch(all_missing) if all_missing else {}
                diag.end("restore.fetch", started, target=target, items=len(all_missing))
                records.update({b: t.record for b, t in tickets.items()})
                excluded_ms += (time.monotonic_ns() - started) / 1e6
                if manager is not None:
                    manager.add(target, state_fetch_ms=(time.monotonic_ns() - started) / 1e6)
                    manager.span(target, "state_fetch", "state-demand-cpu", started)
            for batch in state_batches(incoming, records, MAX_SNAPSHOT_BLOCKS, decoder):
                batch_tickets = {b: tickets[b] for b in batch if b in tickets}
                plans, values = {}, {}
                started = time.monotonic_ns()
                for block in batch:
                    record = records.get(block)
                    value = None if record is None else record.get("payload", record.get("tensor"))
                    if value is None:
                        values[block] = (None, 0)
                        continue
                    if isinstance(value, StatePayload):
                        has_compressed = True
                        if decoder is None:
                            validate_state_payload(value)
                        rows = int(record.get("row_count", value.row_count))
                        if rows != int(value.row_count):
                            raise ValueError("state record/payload row count mismatch")
                        if decoder is not None:
                            with state_range("state_demand_parse", target):
                                plans[block] = tickets[block].prepared if block in tickets else decoder.prepare(value)
                    else:
                        if not torch.is_tensor(value) or value.ndim != 2 or value.shape[1] != 118:
                            raise ValueError("invalid flat optimizer state shape")
                        rows = int(record.get("row_count", value.shape[0]))
                        if rows != value.shape[0]:
                            raise ValueError("state record/tensor row count mismatch")
                    if not 0 <= rows <= self.block_size:
                        raise ValueError("optimizer state rows exceed slot capacity")
                    if int(record.get("step", 0)) < 0 or int(record.get("version", 0)) < 0:
                        raise ValueError("invalid optimizer state step/version")
                    values[block] = (value, rows)
                if manager is not None:
                    manager.add(target, state_parsepack_ms=(time.monotonic_ns() - started) / 1e6)
                    manager.span(target, "state_parsepack", "state-demand-cpu", started)
                diag.end("restore.parse", started, target=target, items=len(batch))
                # All CPU validation above precedes any write to this batch.
                demand_blocks = [b for b in batch if b in plans and plans[b].supported and b not in tickets]
                groups = {}
                if demand_blocks:
                    if len(demand_flights) >= 2:
                        finish_oldest(demand_only=True)
                    uploaded = decoder_call(lambda: decoder.stage(
                        [plans[b] for b in demand_blocks], prefetch=False), "state_demand_stage")
                    demand_uploads.append(uploaded)
                    groups[uploaded] = [(b, i) for i, b in enumerate(demand_blocks)]
                for block, ticket in batch_tickets.items():
                    groups.setdefault(ticket.uploaded, []).append((block, ticket.index))
                gpu_blocks = set()
                for uploaded, members in groups.items():
                    # Two demand workspaces allow H2D of the next validated
                    # batch while the previous batch decodes on its stream.
                    pending = decoder_call(lambda: decoder.restore(uploaded,
                        [slots[b] for b, _ in members],
                        self._get_resident_state_descriptor(for_decoder=True), self.block_size,
                        indices=[i for _, i in members], ready_events=ready_events))
                    self._account_uploaded_state_bytes(uploaded)
                    self._add_transfer_bytes('xfer_state_admit_h2d_bytes',
                                             pending.stats.get('h2d_bytes', 0))
                    demand_upload = any(b in demand_blocks for b, _ in members)
                    work = (pending, uploaded, demand_upload, target, manager)
                    flights.append(work)
                    (demand_flights if demand_upload else prefetch_flights).append(work)
                    gpu_blocks.update(b for b, _ in members)
                for block in batch:
                    value, rows = values[block]
                    if rows < self.block_size:
                        clears.append((slots[block], rows))
                    if value is None:
                        stats["persistent_state_misses"] += 1
                        continue
                    if block not in gpu_blocks:
                        self._restore_slot_payload(block, slots[block], value, rows)
                        has_fallback_writes = True
                    restored[block] = (records[block], rows)
                    if block in tickets:
                        successful_tickets.append(tickets[block])
            if decoder is not None and clears:
                clear_pending = decoder_call(lambda: decoder.clear(
                    [s for s, _ in clears], [r for _, r in clears],
                    self._get_resident_state_descriptor(for_decoder=True),
                    self.block_size, ready_events=ready_events), "state_tail_clear")
                self._add_transfer_bytes("xfer_state_admit_h2d_bytes",
                                         getattr(clear_pending, "stats", {}).get("h2d_bytes", 0))
            elif clears:
                # Fallback tail clear is independent of payload decoding.
                for slot, rows in clears:
                    for name, _, width, _ in self.COMPONENT_SPECS:
                        self._exp_avg[name].view(-1, self.block_size, width)[slot, rows:].zero_()
                        self._exp_avg_sq[name].view(-1, self.block_size, width)[slot, rows:].zero_()
            if (defer_restore_wait and getattr(decoder, "decode_stream", None) is not None
                    and (flights or clear_pending is not None or has_fallback_writes)):
                # Publish ownership before recording the marker so failures
                # still leave all asynchronous work reachable by the barrier.
                self._deferred_state_restores.extend(flights)
                flights.clear()
                if clear_pending is not None:
                    self._deferred_state_restores.append((clear_pending, None, False, target, manager))
                    clear_pending = None
                if has_fallback_writes:
                    # The entry ready event predates these current-stream writes.
                    fallback_event = torch.cuda.Event()
                    fallback_event.record(torch.cuda.current_stream(self.device))
                    self._deferred_state_restores.append((
                        _PendingStateRestoreEvent(fallback_event), None, False, target, manager))
                    decoder.decode_stream.wait_event(fallback_event)
                self._pending_restore_event = torch.cuda.Event()
                self._pending_restore_event.record(decoder.decode_stream)
            else:
                while flights:
                    finish_oldest()
                if clear_pending is not None:
                    started = time.monotonic_ns()
                    clear_pending.finish()
                    self._account_state_restore((clear_pending, None, False, target, manager), started)
                    clear_pending = None
                if has_fallback_writes or (clears and decoder is None):
                    self._finish_state_stream()
            if restored:
                restore_wall_ms = max(0.0, (time.perf_counter() - wall_start) * 1000 - excluded_ms)
                stats["state_admit_h2d_ms"] = float(stats.get("state_admit_h2d_ms", 0)) + restore_wall_ms
                if has_compressed:
                    stats["state_decode_ms"] += restore_wall_ms
            peek = getattr(self._state_extent_cache, "peek_block_state", None)

            def same_record(current, expected):
                return (current.get("payload", current.get("tensor")) is
                        expected.get("payload", expected.get("tensor"))
                        and int(current.get("step", 0)) == int(expected.get("step", 0))
                        and int(current.get("version", 0)) == int(expected.get("version", 0)))

            consume_many = getattr(cache, "consume_block_states_if_match", None)
            if callable(consume_many):
                consume_many({block: dict(payload=record.get("payload", record.get("tensor")),
                    step=int(record.get("step", 0)), version=int(record.get("version", 0)))
                    for block, (record, _) in restored.items()})
            else:
                # Fake/legacy caches retain the per-record generation check.
                if callable(peek):
                    for block, (record, _) in restored.items():
                        current = peek(block)
                        if current is not None and not same_record(current, record):
                            raise RuntimeError(f"optimizer state changed during restore for block {block}")
                consume = getattr(cache, "take_block_state_if_match", None)
                for block, (record, _) in restored.items():
                    if callable(consume):
                        taken = consume(block, payload=record.get("payload", record.get("tensor")),
                                step=int(record.get("step", 0)), version=int(record.get("version", 0)))
                        if taken is None and callable(peek):
                            current = peek(block)
                            if current is not None and not same_record(current, record):
                                raise RuntimeError(f"optimizer state changed during consume for block {block}")
            if manager is not None:
                manager.release(successful_tickets, consumed=True)
            return restored
        except BaseException:
            self._deferred_state_restores.extend(flights)
            if clear_pending is not None:
                self._deferred_state_restores.append((clear_pending, None, False, target, manager))
            for uploaded in demand_uploads:
                try:
                    uploaded.drop()
                except BaseException:
                    pass  # Keep the original restore/validation failure.
            if manager is not None:
                try:
                    manager.release(all_claims)
                except BaseException:
                    pass
            raise

    def set_resident_blocks(self, block_ids: Union[Iterable[int], OwnedResidentBlocks], *, target_iteration=None,
                            defer_restore_wait: bool = False, phase_clock=None) -> None:
        with phase('wall_state_admit_ms', phase_clock):
            # Gaussian cache callbacks can run on a worker thread while a new
            # resident set is being committed.  Serialize the state transaction so
            # a callback cannot observe or mutate its temporary copies halfway
            # through admission/eviction.
            with self._admission_lock, ExitStack() as state_guard:
                state_guard.enter_context(diag.lock(self._state_lock, "restore.state"))
                manager = self._state_prefetch_manager
                self._state_admission_claims = {}
                try:
                    with manager.demand() if manager is not None else nullcontext():
                        self._set_resident_blocks_impl(block_ids, target_iteration=target_iteration,
                                                      state_guard=state_guard,
                                                      defer_restore_wait=defer_restore_wait)
                except BaseException:
                    if manager is not None:
                        try:
                            manager.release(list(self._state_admission_claims.values()))
                        except BaseException:
                            pass
                    raise
                else:
                    if manager is not None:
                        manager.release(list(self._state_admission_claims.values()))
                finally:
                    self._state_admission_claims = {}

    def _set_resident_blocks_impl(self, block_ids: Union[Iterable[int], OwnedResidentBlocks], *, target_iteration=None,
                                  state_guard, defer_restore_wait: bool = False) -> None:
        self._finish_deferred_state_restores()
        if self._residency_corrupted:
            raise RuntimeError(
                "[GPUResidentAdam] optimizer is unusable after a failed resident "
                "slot clear; recreate it before changing the resident set"
            )
        if isinstance(block_ids, OwnedResidentBlocks):
            next_resident = block_ids.blocks
            if (block_ids.owner is not self._state_owner_source
                    or block_ids.owner.flags.writeable or block_ids.rank != self._state_owner_rank):
                self._validate_state_ownership(next_resident)
        else:
            next_resident = {int(block_id) for block_id in block_ids}
            self._validate_state_ownership(next_resident)
        previous_resident = self._resident_blocks
        evicted = previous_resident - next_resident
        incoming = next_resident - previous_resident

        if len(next_resident) > self._allocated_slots:
            self._ensure_storage(len(next_resident), state_guard=state_guard)

        manager = self._state_prefetch_manager
        target = -1 if target_iteration is None else int(target_iteration)
        self._state_encode_source_iteration = target
        incoming_order = sorted(incoming)
        try:
            claim_start = diag.start()
            claimed = manager.claim(target, incoming_order) if manager is not None else {}
            diag.end("restore.claim", claim_start, target=target, items=len(claimed))
            self._state_admission_claims = claimed
        except BaseException:
            self._residency_corrupted = True
            raise
        if not incoming and not evicted:
            # Claim above still surfaces asynchronous failures. No slots,
            # generations or pending restore work change on this path.
            self._resident_block_steps += len(next_resident)
            if manager is not None and target_iteration is not None:
                manager.retire(target)
            self._update_state_stats()
            return
        changed = incoming | evicted
        with self._state_generation_lock:
            for block in changed:
                self._state_generations[block] = self._state_generations.get(block, 0) + 1
            self._prefetch_resident = previous_resident | next_resident
        if manager is not None:
            manager.invalidate(changed)

        next_block_to_slot = dict(self._block_to_slot)
        next_slot_to_block = list(self._slot_to_block)
        next_free_slots = list(self._free_slots)
        next_slot_steps = list(self._slot_steps)
        next_slot_initialized = list(self._slot_initialized)
        next_slot_row_counts = list(self._slot_row_counts)
        next_logical_state_blocks = self._logical_state_blocks
        next_logical_state_bytes = self._logical_state_bytes
        next_stats = dict(self._stats)
        extent_restore = (self._persistent_state_enabled and self._state_extent_enabled
                          and self._state_extent_cache is not None)
        edit_cpu_cache = self._persistent_state_enabled and not extent_restore
        next_cpu_state_cache = dict(self._cpu_state_cache) if edit_cpu_cache else self._cpu_state_cache
        next_cpu_state_lru = OrderedDict(self._cpu_state_lru) if edit_cpu_cache else self._cpu_state_lru
        next_cpu_state_cache_bytes = int(self._cpu_state_cache_bytes)

        batch_encode_supported = (
            self.device.type == "cuda"
            and self._state_quantization == "int8"
            and self._state_quant_tile_size in SUPPORTED_QTILE_SIZES
        )
        batch_encode_specs, single_encode_specs = [], []
        with phase('wall_state_evict_snapshot_ms'):
            for block_id in evicted:
                slot = next_block_to_slot.pop(block_id)
                if next_slot_initialized[slot]:
                    self._add_transfer_bytes('xfer_state_evict_raw_bytes',
                        next_slot_row_counts[slot] * self._logical_state_bytes_per_row())
                    if (
                        self._persistent_state_enabled
                        and self._state_extent_enabled
                        and self._state_extent_cache is not None
                    ):
                        if self._state_quantization != "off":
                            rows = int(next_slot_row_counts[slot])
                            specs = (batch_encode_specs if batch_encode_supported
                                     and 0 < rows <= 4096 else single_encode_specs)
                            specs.append((block_id, slot, rows))
                        else:
                            snapshot_start = time.perf_counter()
                            flat_state, state_step = self._snapshot_slot_payload(block_id, slot)
                            next_stats["state_evict_d2h_ms"] = (
                                float(next_stats.get("state_evict_d2h_ms", 0.0))
                                + (time.perf_counter() - snapshot_start) * 1000.0
                            )
                            self._add_transfer_bytes('xfer_state_evict_quant_bytes', flat_state.nbytes)
                            self._next_state_version(block_id)
                            self._state_extent_cache.attach_block_state(
                                block_id,
                                flat_state,
                                step=state_step,
                                state_version=self._state_block_versions((block_id,))[0],
                            )
                        next_stats["persistent_state_saves"] += 1
                    elif self._persistent_state_enabled:
                        snapshot_start = time.perf_counter()
                        cached_state = self._snapshot_slot_state(block_id, slot)
                        self._add_transfer_bytes('xfer_state_evict_quant_bytes',
                                                 int(cached_state['row_count']) * self._logical_state_bytes_per_row())
                        next_stats["state_evict_d2h_ms"] = (
                            float(next_stats.get("state_evict_d2h_ms", 0.0))
                            + (time.perf_counter() - snapshot_start) * 1000.0
                        )
                        self._next_state_version(block_id)
                        previous_state = next_cpu_state_cache.get(block_id)
                        if previous_state is not None:
                            next_cpu_state_cache_bytes -= self._state_cache_entry_bytes(
                                previous_state
                            )
                        next_cpu_state_cache[block_id] = cached_state
                        next_cpu_state_lru.pop(block_id, None)
                        next_cpu_state_lru[block_id] = None
                        next_cpu_state_cache_bytes += self._state_cache_entry_bytes(
                            cached_state
                        )
                        next_stats["persistent_state_saves"] += 1
                        if (
                            self.state_mode == "resident_ssd_cache"
                            and block_id in self._cpu_blocks_unavailable
                        ):
                            next_cpu_state_cache.pop(block_id, None)
                            next_cpu_state_lru.pop(block_id, None)
                            next_cpu_state_cache_bytes -= self._state_cache_entry_bytes(
                                cached_state
                            )
                            self._queue_ssd_state(
                                block_id,
                                cached_state,
                                stats=next_stats,
                            )
                    next_stats["state_evictions"] += 1
                    next_logical_state_blocks -= 1
                    next_logical_state_bytes -= (
                        next_slot_row_counts[slot] * self._logical_state_bytes_per_row()
                    )
                next_slot_to_block[slot] = None
                next_slot_steps[slot] = 0
                next_slot_initialized[slot] = False
                next_slot_row_counts[slot] = 0
                next_free_slots.append(slot)

            for offset in range(0, len(batch_encode_specs), MAX_SNAPSHOT_BLOCKS):
                specs = batch_encode_specs[offset:offset + MAX_SNAPSHOT_BLOCKS]
                for block_id, _, _ in specs:
                    self._next_state_version(block_id)
                snapshot_ms, backpressure_ms = self._submit_state_encode_batch(specs)
                next_stats["state_evict_d2h_ms"] += snapshot_ms
                next_stats["encode_backpressure_ms"] += backpressure_ms
            for block_id, slot, rows in single_encode_specs:
                self._next_state_version(block_id)
                snapshot_ms, backpressure_ms = self._submit_state_encode(block_id, slot, rows)
                next_stats["state_evict_d2h_ms"] += snapshot_ms
                next_stats["encode_backpressure_ms"] += backpressure_ms

        incoming_slots: List[int] = []
        for block_id in incoming_order:
            if not next_free_slots:
                raise RuntimeError("[GPUResidentAdam] internal slot allocation invariant failed")
            slot = next_free_slots.pop()
            next_block_to_slot[block_id] = slot
            next_slot_to_block[slot] = block_id
            next_slot_steps[slot] = 0
            next_slot_initialized[slot] = False
            next_slot_row_counts[slot] = 0
            incoming_slots.append(slot)

        try:
            if extent_restore:
                restored = self._restore_extent_incoming(incoming_order, next_block_to_slot,
                    target, claimed, next_stats, state_guard=state_guard, defer_restore_wait=defer_restore_wait)
                for block_id, (record, row_count) in restored.items():
                    slot = next_block_to_slot[block_id]
                    next_slot_steps[slot] = int(record.get("step", 0))
                    next_slot_initialized[slot] = True
                    next_slot_row_counts[slot] = row_count
                    next_logical_state_blocks += 1
                    next_logical_state_bytes += row_count * self._logical_state_bytes_per_row()
                    next_stats["persistent_state_hits"] += 1
                    next_stats["persistent_state_restores"] += 1
            else:
                self._clear_slots(incoming_slots)
            if self._persistent_state_enabled and not extent_restore:
                for block_id in incoming_order:
                    slot = next_block_to_slot[block_id]
                    cached_state = next_cpu_state_cache.get(block_id)
                    if cached_state is not None:
                        next_cpu_state_lru.pop(block_id, None)
                        next_cpu_state_lru[block_id] = None
                        next_stats["persistent_state_cpu_hits"] += 1
                    elif (
                        self.state_mode == "resident_ssd_cache"
                        and self._ssd_state_store is not None
                    ):
                        load_start = time.perf_counter()
                        cached_state = self._ssd_state_store.load(block_id)
                        next_stats["state_load_from_ssd_ms"] = (
                            float(next_stats.get("state_load_from_ssd_ms", 0.0))
                            + (time.perf_counter() - load_start) * 1000.0
                        )
                        if cached_state is not None:
                            next_stats["persistent_state_ssd_hits"] += 1
                            previous_state = next_cpu_state_cache.get(block_id)
                            if previous_state is not None:
                                next_cpu_state_cache_bytes -= self._state_cache_entry_bytes(
                                    previous_state
                                )
                            next_cpu_state_cache[block_id] = cached_state
                            next_cpu_state_lru.pop(block_id, None)
                            next_cpu_state_lru[block_id] = None
                            next_cpu_state_cache_bytes += self._state_cache_entry_bytes(
                                cached_state
                            )
                            self._state_versions[block_id] = max(
                                int(self._state_versions.get(block_id, 0)),
                                int(self._ssd_state_store.state_version(block_id)),
                            )
                    if cached_state is None:
                        next_stats["persistent_state_misses"] += 1
                        continue
                    restore_start = time.perf_counter()
                    self._restore_slot_state(block_id, slot, cached_state)
                    next_stats["state_admit_h2d_ms"] = (
                        float(next_stats.get("state_admit_h2d_ms", 0.0))
                        + (time.perf_counter() - restore_start) * 1000.0
                    )
                    next_slot_steps[slot] = int(cached_state["step"])
                    next_slot_initialized[slot] = True
                    row_count = int(cached_state["row_count"])
                    next_slot_row_counts[slot] = row_count
                    next_logical_state_blocks += 1
                    next_logical_state_bytes += (
                        row_count * self._logical_state_bytes_per_row()
                    )
                    next_stats["persistent_state_hits"] += 1
                    next_stats["persistent_state_restores"] += 1
            if incoming_slots and not extent_restore:
                self._finish_state_stream()
        except BaseException as error:
            self._residency_corrupted = True
            if hasattr(error, "add_note"):
                error.add_note(
                    "[GPUResidentAdam] resident slot clear may be partial; "
                    "optimizer is poisoned and must be recreated"
                )
            raise

        self._resident_block_steps += len(next_resident)
        self._resident_admissions += len(incoming)
        self._slot_map_version += 1
        self._block_to_slot = next_block_to_slot
        self._slot_to_block = next_slot_to_block
        self._free_slots = next_free_slots
        self._slot_steps = next_slot_steps
        self._slot_initialized = next_slot_initialized
        self._slot_row_counts = next_slot_row_counts
        self._logical_state_blocks = next_logical_state_blocks
        self._logical_state_bytes = next_logical_state_bytes
        self._stats = next_stats
        self._cpu_state_cache = next_cpu_state_cache
        self._cpu_state_lru = next_cpu_state_lru
        self._cpu_state_cache_bytes = next_cpu_state_cache_bytes
        self._resident_blocks = next_resident
        with self._state_generation_lock:
            self._prefetch_resident = set(next_resident)
        if manager is not None and target_iteration is not None:
            manager.retire(target)
        self._update_state_stats()

    def flush_persistent_state(self) -> None:
        """Drain asynchronous SSD writes and publish a complete index."""

        with self._admission_lock, self._state_lock:
            self._finish_deferred_state_restores()
            self.drain_state_prefetch()
            self._drain_state_encode_queue()
            if self._ssd_state_store is not None:
                self._ssd_state_store.flush()
                self._update_state_stats()

    def export_persistent_state(self, checkpoint_dir: str) -> Optional[Dict[str, Any]]:
        """Save checkpoint moments independently of the eviction persistence policy."""

        with self._admission_lock, self._state_lock:
            self._finish_deferred_state_restores()
            self.drain_state_prefetch()
            self._drain_state_encode_queue()
            if self.state_mode == "resident_blocks":
                from storage.resident_optimizer_checkpoint import write_resident_checkpoint

                if str(getattr(self, "_paper_optimizer_algorithm", self._stats.get("algorithm", "adam"))) != "adam":
                    return None
                if self._residency_corrupted:
                    raise RuntimeError("Cannot checkpoint corrupted resident optimizer state")
                self._finish_state_stream()
                return write_resident_checkpoint(self, checkpoint_dir)
            if self._ssd_state_store is None:
                return None
            self._finish_state_stream()
            resident_states = {}
            for block_id, slot in self._block_to_slot.items():
                if self._slot_initialized[slot]:
                    resident_states[int(block_id)] = self._snapshot_slot_state(block_id, slot)
            state_versions = dict(self._state_versions)
            manifest = self._ssd_state_store.export_checkpoint(
                checkpoint_dir,
                resident_states,
                state_overrides=dict(self._cpu_state_cache),
                state_versions=state_versions,
                block_size=self.block_size,
                optimizer_algorithm="adam",
            )
            self._update_state_stats()
            return manifest

    def restore_resident_checkpoint(self, manifest_path: str) -> Dict[str, Any]:
        """Restore the saved resident set without enabling state retention on eviction."""
        from storage.resident_optimizer_checkpoint import iter_verified_resident_blocks

        with self._admission_lock, self._state_lock:
            if (self.state_mode != "resident_blocks" or self._persistent_state_enabled
                    or self._ssd_state_store is not None or self._state_extent_enabled):
                raise RuntimeError("Resident checkpoint restore requires resident_blocks mode")
            if self._resident_blocks or self._allocated_slots:
                raise RuntimeError("Resident checkpoint must be restored before residency is initialized")
            widths = {name: width for name, _, width, _ in self.COMPONENT_SPECS}
            manifest = None
            cand_exp_avg, cand_exp_avg_sq = {}, {}
            cand_bias = cand_denom = None
            cand_block_to_slot = {}
            cand_slot_to_block, cand_steps, cand_initialized, cand_rows = [], [], [], []
            capacity = 0

            def precheck(validated_manifest):
                nonlocal manifest, capacity, cand_bias, cand_denom
                ids = validated_manifest["resident_block_ids"]
                if self._state_block_owner is not None:
                    for block in ids:
                        if (block >= self._state_block_owner.numel()
                                or int(self._state_block_owner[block]) != self._state_owner_rank):
                            raise ValueError(f"Resident checkpoint block {block} is not owned by this rank")
                manifest = validated_manifest
                capacity = max(len(ids), self.capacity_blocks, 1) if ids else 0
                for name, width in widths.items():
                    cand_exp_avg[name] = torch.zeros(
                        (capacity * self.block_size, width), dtype=torch.float32, device=self.device)
                    cand_exp_avg_sq[name] = torch.zeros_like(cand_exp_avg[name])
                cand_bias = torch.ones(capacity, dtype=torch.float32, device=self.device)
                cand_denom = torch.ones_like(cand_bias)
                cand_block_to_slot.update((block, slot) for slot, block in enumerate(ids))
                cand_slot_to_block.extend(ids + [None] * (capacity - len(ids)))
                cand_steps.extend([0] * capacity)
                cand_initialized.extend([False] * capacity)
                cand_rows.extend([0] * capacity)

            # Nothing is published until every payload and current-stream write succeeds.
            logical_blocks = logical_bytes = 0
            for block, metadata, state, _ in iter_verified_resident_blocks(
                    manifest_path, component_widths=widths, block_size=self.block_size,
                    expected_algorithm=str(getattr(self, "_paper_optimizer_algorithm", "adam")),
                    precheck_fn=precheck):
                slot = cand_block_to_slot[block]
                rows = int(state["row_count"])
                start = slot * self.block_size
                for name in widths:
                    cand_exp_avg[name][start:start + rows].copy_(state["exp_avg"][name])
                    cand_exp_avg_sq[name][start:start + rows].copy_(state["exp_avg_sq"][name])
                cand_steps[slot] = int(state["step"])
                cand_initialized[slot] = True
                cand_rows[slot] = rows
                logical_blocks += 1
                logical_bytes += rows * self._logical_state_bytes_per_row()
                del state
            self._finish_state_stream()

            self._exp_avg, self._exp_avg_sq = cand_exp_avg, cand_exp_avg_sq
            self._bias_correction1, self._denom_scale = cand_bias, cand_denom
            self._allocated_slots = capacity
            self._block_to_slot, self._slot_to_block = cand_block_to_slot, cand_slot_to_block
            self._slot_steps, self._slot_initialized = cand_steps, cand_initialized
            self._slot_row_counts = cand_rows
            self._free_slots = list(range(capacity - 1, len(cand_block_to_slot) - 1, -1))
            self._resident_blocks = set(manifest["resident_block_ids"])
            self._resident_block_steps = len(self._resident_blocks)
            self._resident_admissions = len(self._resident_blocks)
            with self._state_generation_lock:
                self._prefetch_resident = set(self._resident_blocks)
            self._logical_state_blocks, self._logical_state_bytes = logical_blocks, logical_bytes
            self._storage_version += 1
            self._slot_map_version += 1
            self._global_optimizer_step = int(manifest["global_optimizer_step"])
            self._update_state_stats()
            return manifest

    def close(self) -> None:
        with self._admission_lock, self._state_lock:
            try:
                self._finish_deferred_state_restores()
                if self._state_prefetch_manager is not None:
                    self._state_prefetch_manager.drain(close=True)
                elif self._state_batch_decoder is not None:
                    self._state_batch_decoder.drain()
                self._drain_state_encode_queue()
            except Exception as error:
                print(
                    "[GPUResidentAdam] WARNING: state encode drain failed during "
                    f"close: {error}"
                )
            self._stop_state_encode_worker()
            if self._state_staging_pool is not None:
                try:
                    self._state_staging_pool.close()
                except Exception as error:
                    print(f"[GPUResidentAdam] WARNING: staging pool close failed: {error}")
            if self._ssd_state_store is not None:
                self._ssd_state_store.close()
                self._ssd_state_store = None

    def _working_set_state_rows(
        self,
        manager,
        local_ids: torch.Tensor,
        *,
        assume_sorted_unique: bool = False,
        validate_mapping: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[int], List[int], List[int]]:
        if local_ids.ndim != 1:
            raise ValueError("[GPUResidentAdam] sparse ids must be one-dimensional")
        if local_ids.numel() == 0:
            empty = torch.empty((0,), dtype=torch.long, device=self.device)
            return empty, empty, [], [], []
        version = getattr(manager, "layout_version", None)
        capacity = int(getattr(manager, "_persistent_slot_capacity", 0))
        fixed = (capacity > 0 and assume_sorted_unique and not validate_mapping
                 and version is not None and getattr(manager, "block_size", None) == self.block_size
                 and len(manager._persistent_block_to_slot) == len(manager.loaded_blocks))
        key = (id(manager), version, self._slot_map_version,
               self._storage_version, self.block_size, capacity if fixed else None)
        cached = self._cached_working_set_layout
        if version is None or cached is None or cached.key != key:
            layout = [None] * capacity if fixed else []
            for block_id in manager.loaded_blocks:
                block_id = int(block_id)
                block_slice = manager.block_to_gpu_slice.get(block_id)
                if block_slice is None:
                    continue
                slot = self._block_to_slot.get(block_id)
                if slot is None:
                    raise RuntimeError(
                        f"[GPUResidentAdam] loaded block {block_id} has no resident state slot"
                    )
                item = (int(block_slice.start), int(block_slice.stop), block_id, slot)
                if fixed:
                    physical = manager._persistent_block_to_slot[block_id]
                    if (not 0 <= physical < capacity or layout[physical] is not None
                            or item[0] != physical * self.block_size
                            or not 0 < item[1] - item[0] <= self.block_size):
                        raise RuntimeError("Invalid persistent parameter slot layout")
                    layout[physical] = item
                else:
                    layout.append(item)
            if not layout or (fixed and not manager.loaded_blocks):
                raise RuntimeError("[GPUResidentAdam] working set contains no resident blocks")
            if fixed:
                starts = ends = None
                slots = torch.tensor([item[3] if item is not None else -1 for item in layout],
                                     dtype=torch.long, device=self.device)
            else:
                layout.sort(key=lambda item: item[0])
                starts, ends, slots = (
                    torch.tensor([item[index] for item in layout], dtype=torch.long, device=self.device)
                    for index in (0, 1, 3)
                )
            layout = tuple(layout)
            cached = _CachedWorkingSetLayout(key, layout, starts, ends, slots)
            self._cached_working_set_layout = cached if version is not None else None
        layout, starts, ends, slots = cached.layout, cached.starts, cached.ends, cached.slots

        if not assume_sorted_unique and local_ids.numel() > 1:
            sorted_unique = (local_ids[1:] > local_ids[:-1]).all()
            if not bool(sorted_unique):
                raise ValueError(
                    "[GPUResidentAdam] sparse ids must be sorted and unique"
                )

        if fixed:
            # Parameter slots and state slots have independent allocation orders.
            safe_positions = torch.div(local_ids, self.block_size, rounding_mode="floor")
            row_in_block = local_ids.remainder(self.block_size)
        else:
            block_positions = torch.searchsorted(ends, local_ids, right=True)
            safe_positions = block_positions.clamp_max(len(layout) - 1)
            row_in_block = local_ids - starts[safe_positions]
        if validate_mapping:
            contained = (block_positions < len(layout)) & (row_in_block >= 0)
            contained &= local_ids < ends[safe_positions]
            if not bool(contained.all()):
                invalid = local_ids[~contained].detach().cpu().tolist()
                raise RuntimeError(
                    "[GPUResidentAdam] sparse ids are not contained in a loaded "
                    f"resident block: {invalid[:8]}"
                )
        state_slots = slots[safe_positions]
        state_rows = state_slots * self.block_size + row_in_block

        touched_positions, touched_counts = torch.unique_consecutive(
            safe_positions, return_counts=True
        )
        touched_pairs_cpu = torch.stack((touched_positions, touched_counts), dim=1).cpu().tolist()
        positions_cpu = [pair[0] for pair in touched_pairs_cpu]
        counts_cpu = [pair[1] for pair in touched_pairs_cpu]
        if fixed and any(layout[position] is None for position in positions_cpu):
            raise RuntimeError("Sparse gradient touches an empty persistent slot")
        touched_blocks = [layout[position][2] for position in positions_cpu]
        touched_slots = [layout[position][3] for position in positions_cpu]
        return state_rows, state_slots, touched_blocks, touched_slots, counts_cpu

    def _update_touched_slot_metadata(
        self,
        manager,
        touched_blocks: List[int],
        touched_slots: List[int],
        touched_counts: List[int],
        beta1: float,
        beta2: float,
    ) -> int:
        cold_rows = 0
        bias_values = []
        denom_values = []
        for block_id, slot, count in zip(touched_blocks, touched_slots, touched_counts):
            if not self._slot_initialized[slot]:
                self._slot_initialized[slot] = True
                block_slice = manager.block_to_gpu_slice[block_id]
                row_count = int(block_slice.stop - block_slice.start)
                self._slot_row_counts[slot] = row_count
                self._logical_state_blocks += 1
                self._logical_state_bytes += row_count * self._logical_state_bytes_per_row()
                self._stats["cold_restarts"] += 1
                self._stats["cold_restarted_rows_touched_total"] += int(count)
                cold_rows += int(count)
            self._slot_steps[slot] += 1
            step = self._slot_steps[slot]
            bias_values.append(1.0 - beta1**step)
            denom_values.append(math.sqrt(1.0 - beta2**step))

        count = len(touched_slots)
        if not count:
            return cold_rows
        if self._metadata_cpu is None or self._metadata_cpu.shape[0] < count:
            capacity = max(count, 2 * (0 if self._metadata_cpu is None else self._metadata_cpu.shape[0]))
            try:
                self._metadata_cpu = torch.empty((capacity, 16), dtype=torch.uint8,
                                                 pin_memory=torch.cuda.is_available())
            except RuntimeError:
                self._metadata_cpu = torch.empty((capacity, 16), dtype=torch.uint8)
        packed_cpu = self._metadata_cpu[:count]
        # One int64 slot and two float32 values per row, without float slot rounding.
        packed_cpu.view(torch.int64)[:, 0].numpy()[:] = touched_slots
        floats = packed_cpu.view(torch.float32)
        floats[:, 2].numpy()[:] = bias_values
        floats[:, 3].numpy()[:] = denom_values
        # Blocking upload makes the reusable host buffer safe on subsequent steps.
        packed = packed_cpu.to(device=self.device, non_blocking=False)
        slot_ids = packed.view(torch.int64)[:, 0]
        values = packed.view(torch.float32)
        self._bias_correction1.index_copy_(0, slot_ids, values[:, 2])
        self._denom_scale.index_copy_(0, slot_ids, values[:, 3])
        return cold_rows

    def _vectorized_component_step(
        self,
        param: torch.Tensor,
        grad: torch.Tensor,
        exp_avg: torch.Tensor,
        exp_avg_sq: torch.Tensor,
        local_rows: torch.Tensor,
        state_rows: torch.Tensor,
        state_slots: torch.Tensor,
        learning_rate: float,
        beta1: float,
        beta2: float,
        eps: float,
    ) -> None:
        avg = exp_avg.index_select(0, state_rows)
        avg_sq = exp_avg_sq.index_select(0, state_rows)
        scaled_grad = grad / float(self.batch_size)
        avg.mul_(beta1).add_(scaled_grad, alpha=1.0 - beta1)
        avg_sq.mul_(beta2).addcmul_(scaled_grad, scaled_grad, value=1.0 - beta2)
        exp_avg.index_copy_(0, state_rows, avg)
        exp_avg_sq.index_copy_(0, state_rows, avg_sq)
        bias = self._bias_correction1.index_select(0, state_slots).unsqueeze(1)
        denom_scale = self._denom_scale.index_select(0, state_slots).unsqueeze(1)
        update = (avg / (avg_sq.sqrt() / denom_scale + eps)) * (learning_rate / bias)
        if self.update_clip_lr_multiple > 0.0:
            limit = abs(learning_rate) * self.update_clip_lr_multiple
            update.clamp_(min=-limit, max=limit)
        values = param.index_select(0, local_rows) - update
        param.index_copy_(0, local_rows, values)

    def _component_step(
        self,
        *,
        param: torch.Tensor,
        grad: torch.Tensor,
        exp_avg: torch.Tensor,
        exp_avg_sq: torch.Tensor,
        local_rows: torch.Tensor,
        state_rows: torch.Tensor,
        state_slots: torch.Tensor,
        learning_rate: float,
        beta1: float,
        beta2: float,
        eps: float,
        width: int,
        gradient_rows: Optional[torch.Tensor] = None,
    ) -> None:
        if triton is None or self.device.type != "cuda":
            if gradient_rows is not None:
                grad = grad.index_select(0, gradient_rows)
            self._vectorized_component_step(
                param,
                grad,
                exp_avg,
                exp_avg_sq,
                local_rows,
                state_rows,
                state_slots,
                learning_rate,
                beta1,
                beta2,
                eps,
            )
            return
        n_rows = int(local_rows.numel())
        grid = (triton.cdiv(n_rows * width, 256),)
        _fused_resident_adam_kernel[grid](
            param,
            grad,
            gradient_rows,
            exp_avg,
            exp_avg_sq,
            local_rows,
            state_rows,
            state_slots,
            self._bias_correction1,
            self._denom_scale,
            n_rows,
            learning_rate,
            beta1,
            beta2,
            eps,
            float(self.batch_size),
            UPDATE_CLIP_LR_MULTIPLE=self.update_clip_lr_multiple,
            WIDTH=width,
            BLOCK_SIZE=256,
            num_warps=4,
        )

    def step(
        self,
        iteration: int,
        gaussians,
        sparse_grad_local_ids: torch.Tensor,
        sparse_grad_components: Dict[str, torch.Tensor],
        trusted_sparse_local_ids: Optional[TrustedSparseLocalIds] = None,
    ) -> Dict[str, Any]:
        if isinstance(sparse_grad_local_ids, TrustedSparseLocalIds):
            trusted_sparse_local_ids = sparse_grad_local_ids
            sparse_grad_local_ids = trusted_sparse_local_ids.ids
        if sparse_grad_local_ids is None or sparse_grad_components is None:
            return {
                "updated_blocks": 0,
                "updated_block_ids": [],
                "touched_rows": 0,
                "cold_rows": 0,
            }
        if sparse_grad_local_ids.numel() == 0:
            return {
                "updated_blocks": 0,
                "updated_block_ids": [],
                "touched_rows": 0,
                "cold_rows": 0,
            }
        if self._residency_corrupted:
            raise RuntimeError(
                "[GPUResidentAdam] optimizer is unusable after a failed resident "
                "slot clear; recreate it before processing another non-empty step"
            )

        with self._admission_lock:
            self._wait_deferred_state_restores_on_stream()
            self._poll_deferred_state_restores()

        manager = getattr(gaussians, "gpu_working_set_manager", None)
        if manager is None or manager.local_to_global_idx is None:
            raise RuntimeError(
                "[GPUResidentAdam] gpu_working_set_manager with local_to_global_idx is required"
            )
        credential = trusted_sparse_local_ids
        version = getattr(manager, "layout_version", None)
        trusted = (
            credential is not None and version is not None
            and (credential.manager_id, credential.layout_version, credential.numel, credential.data_ptr)
            == (id(manager), version, sparse_grad_local_ids.numel(), sparse_grad_local_ids.data_ptr())
            and sparse_grad_local_ids.device == self.device
            and sparse_grad_local_ids.dtype == torch.long
            and sparse_grad_local_ids.is_contiguous()
        )
        gradient_rows = credential.gradient_rows if credential is not None else None
        if gradient_rows is not None:
            if (not trusted or gradient_rows.device != sparse_grad_local_ids.device
                    or gradient_rows.dtype != torch.long or gradient_rows.ndim != 1
                    or gradient_rows.numel() != sparse_grad_local_ids.numel()
                    or not gradient_rows.is_contiguous()):
                raise RuntimeError("Stale or invalid indexed Adam gradient layout")
            for name, _, width, _ in self.COMPONENT_SPECS:
                grad = sparse_grad_components[name]
                if (grad.shape[0] != credential.source_count
                        or grad.numel() != credential.source_count * width
                        or grad.device != gradient_rows.device):
                    raise RuntimeError(f"Invalid indexed Adam source for {name}")
        local_rows = sparse_grad_local_ids if trusted else sparse_grad_local_ids.to(
            device=self.device, dtype=torch.long
        ).contiguous()
        state_rows, state_slots, touched_blocks, touched_slots, touched_counts = (
            self._working_set_state_rows(manager, local_rows, assume_sorted_unique=trusted)
        )

        component_lrs = self._normalize_columns_lr(
            getattr(gaussians.optimizer, "columns_lr", None)
        )
        beta1, beta2 = gaussians.optimizer.param_groups[0]["betas"]
        beta1 = float(beta1)
        beta2 = float(beta2)
        eps = float(gaussians.optimizer.param_groups[0]["eps"])
        cold_rows = self._update_touched_slot_metadata(
            manager,
            touched_blocks,
            touched_slots,
            touched_counts,
            beta1,
            beta2,
        )

        param_views = {
            name: getattr(gaussians, attr_name).data
            for name, attr_name, _, _ in self.COMPONENT_SPECS
        }
        for name, _, width, _ in self.COMPONENT_SPECS:
            if name not in sparse_grad_components:
                raise KeyError(
                    f"[GPUResidentAdam] Missing sparse_grad_components[{name!r}] "
                    f"at iter={iteration}"
                )
            param = param_views[name]
            grad = sparse_grad_components[name]
            if gradient_rows is not None:
                grad = grad.contiguous()
            if not param.is_contiguous() or not grad.is_contiguous():
                raise RuntimeError(
                    f"[GPUResidentAdam] {name} parameter and gradient must be contiguous"
                )
            self._component_step(
                param=param,
                grad=grad,
                exp_avg=self._exp_avg[name],
                exp_avg_sq=self._exp_avg_sq[name],
                local_rows=local_rows,
                state_rows=state_rows,
                state_slots=state_slots,
                learning_rate=component_lrs[name],
                beta1=beta1,
                beta2=beta2,
                eps=eps,
                width=width,
                gradient_rows=gradient_rows,
            )

        touched_rows = int(local_rows.numel())
        self._stats["optimizer_rows_touched_total"] += touched_rows
        self._update_state_stats()
        return {
            "updated_blocks": len(touched_blocks),
            "updated_block_ids": list(touched_blocks),
            "touched_rows": touched_rows,
            "cold_rows": int(cold_rows),
        }

    def _add_transfer_bytes(self, field, size):
        counters = getattr(self, '_step_transfer_bytes', None)
        if counters is None:
            counters = self._step_transfer_bytes = {}
        if counters.get(field) is not None or field not in counters:
            counters[field] = counters.get(field, 0) + int(size)

    def _mark_async_state_d2h(self):
        # Already-emitted step rows cannot be backfilled when the worker
        # completes. None means unavailable in this time domain, never zero.
        counters = getattr(self, '_step_transfer_bytes', None)
        if counters is None:
            counters = self._step_transfer_bytes = {}
        counters['xfer_state_evict_quant_bytes'] = None

    def _record_state_d2h_completion(self, jobs, pending, payloads, started):
        summary = getattr(self, '_state_transfer_summary_enabled', False)
        if not summary and not getattr(self, '_state_transfer_timeline_enabled', False):
            return
        payload_bytes = getattr(pending, 'payload_d2h_bytes', None)
        sidecar_bytes = getattr(pending, 'sidecar_d2h_bytes', None)
        if payload_bytes is None or sidecar_bytes is None:
            return  # Legacy/test pending objects do not establish copy sizes.
        by_source = {}
        for job, payload in zip(jobs, payloads):
            source = str(job.source_iteration)
            by_source[source] = by_source.get(source, 0) + int(payload.compressed_size)
        if summary:
            with self._state_encode_lock:
                self._state_transfer_events.append(dict(
                    name="state_encode_d2h_completed", payload_bytes_by_source_iteration=by_source,
                    payload_d2h_bytes=int(payload_bytes), sidecar_d2h_bytes=int(sidecar_bytes),
                ))
            return
        completed = time.perf_counter_ns()
        event = dict(name='state_encode_d2h_completed', lane='background_state',
                     target_iteration=min(job.source_iteration for job in jobs),
                     source_iterations=sorted({job.source_iteration for job in jobs}),
                     source_block_ids=[job.block_id for job in jobs],
                     payload_bytes_by_source_iteration=by_source,
                     payload_d2h_bytes=int(payload_bytes), sidecar_d2h_bytes=int(sidecar_bytes),
                     bytes=int(payload_bytes) + int(sidecar_bytes),
                     start_ns=int(started * 1e9), end_ns=completed,
                     timing_source='host_async_encode_completion',
                     duration_scope='Host encode submit through existing finish; not CUDA D2H duration')
        with self._state_encode_lock:
            self._state_transfer_events.append(event)

    def take_transfer_bytes(self):
        counters = getattr(self, '_step_transfer_bytes', {})
        self._step_transfer_bytes = {}
        return {field: (None if counters.get(field, 0) is None else int(counters.get(field, 0))) for field in (
            'xfer_state_evict_raw_bytes', 'xfer_state_evict_quant_bytes',
            'xfer_state_admit_h2d_bytes')}

    def get_light_error_counts(self):
        # Worker counters are separate from the transaction's copied _stats.
        return {key: int(self._stats.get(key, 0)) +
                     int(self._state_encode_counters.get(key, 0))
                for key in ('encode_errors', 'owner_violations')}

    def _account_uploaded_state_bytes(self, uploaded):
        # A shared compressed upload may supply multiple subsets/steps. Count
        # its actual packed bytes exactly once, when first consumed by a slot.
        if not getattr(uploaded, '_tide_admit_bytes_accounted', False):
            self._add_transfer_bytes('xfer_state_admit_h2d_bytes',
                                     uploaded.stats.get('h2d_bytes', 0))
            uploaded._tide_admit_bytes_accounted = True

    def get_stats(self) -> Dict[str, Any]:
        with self._state_lock:
            self._update_state_stats()
            stats = dict(self._stats)
            with self._state_encode_lock:
                counters = dict(self._state_encode_counters)
            queue = self._state_encode_queue
        # The encode worker owns these counters so a concurrent
        # ``_set_resident_blocks_impl`` cannot overwrite its updates.
        for key, value in counters.items():
            if key in ("encode_queue_depth", "encode_queue_peak"):
                stats[key] = max(int(stats.get(key, 0)), int(value))
            else:
                stats[key] = stats.get(key, 0) + value
        if queue is not None:
            stats["encode_queue_depth"] = int(queue.qsize())
        return stats

    def take_state_timing_deltas(self) -> Dict[str, float]:
        """Per-step deltas of the state-path timers (no index walk)."""

        keys = (
            "state_evict_d2h_ms",
            "state_admit_h2d_ms",
            "state_load_from_ssd_ms",
            "persistent_state_stats_ms",
            "encode_wait_ms",
            "encode_backpressure_ms",
        )
        with self._state_lock:
            deltas = {}
            for key in keys:
                current = float(self._stats.get(key, 0.0))
                previous = float(self._state_timing_baseline.get(key, 0.0))
                deltas[key] = max(0.0, current - previous)
                self._state_timing_baseline[key] = current
            return deltas
