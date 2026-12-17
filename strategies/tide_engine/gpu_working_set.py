"""
GPU Working Set Manager for the Pure SSD/Tide path.

This module manages dynamic GPU memory allocation for visible Gaussian blocks.
In the TideGS out-of-core path, all parameters are stored as block records
and only the resident blocks are materialized on GPU per iteration.

Architecture:
- SSD Storage: Cold storage for all Gaussians (59 dims: xyz+scale+rot+opacity+SH)
- CPU RAM: Warm cache with LRU eviction and separate pinned transfer slots
- GPU VRAM: Hot working set (resident blocks)

Key features:
- Unified 59-float block layout: xyz, scaling, rotation, opacity, features_dc, features_rest
- Dynamic allocation: Only visible blocks occupy GPU memory
- Block-wise transfer: Efficient CPU→GPU transfers via pinned memory
"""

import torch
from utils import scaling_diag as diag
from utils.tide_trace import tide_range
import numpy as np
import threading
import time
from typing import Dict, List, Optional, Tuple

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover
    triton = None
    tl = None


if triton is not None:

    @triton.jit
    def _pack_resident_rows_kernel(
        source_xyz,
        source_scaling,
        source_rotation,
        source_opacity,
        source_features_dc,
        source_features_rest,
        source_starts,
        row_counts,
        output_starts,
        output,
        COPY_BLOCK_SIZE: tl.constexpr,
    ):
        block_position = tl.program_id(0)
        row_count = tl.load(row_counts + block_position)
        offsets = tl.program_id(1) * COPY_BLOCK_SIZE + tl.arange(0, COPY_BLOCK_SIZE)
        mask = offsets < row_count * 59
        row = offsets // 59
        column = offsets - row * 59
        source_row = tl.load(source_starts + block_position) + row
        output_offset = (tl.load(output_starts + block_position) + row) * 59 + column

        value = tl.zeros((COPY_BLOCK_SIZE,), dtype=tl.float32)
        xyz_mask = mask & (column < 3)
        scaling_mask = mask & (column >= 3) & (column < 6)
        rotation_mask = mask & (column >= 6) & (column < 10)
        opacity_mask = mask & (column == 10)
        dc_mask = mask & (column >= 11) & (column < 14)
        rest_mask = mask & (column >= 14)
        value += tl.load(source_xyz + source_row * 3 + column, mask=xyz_mask, other=0.0)
        value += tl.load(
            source_scaling + source_row * 3 + (column - 3),
            mask=scaling_mask,
            other=0.0,
        )
        value += tl.load(
            source_rotation + source_row * 4 + (column - 6),
            mask=rotation_mask,
            other=0.0,
        )
        value += tl.load(source_opacity + source_row, mask=opacity_mask, other=0.0)
        value += tl.load(
            source_features_dc + source_row * 3 + (column - 11),
            mask=dc_mask,
            other=0.0,
        )
        value += tl.load(
            source_features_rest + source_row * 45 + (column - 14),
            mask=rest_mask,
            other=0.0,
        )
        tl.store(output + output_offset, value, mask=mask)

    @triton.jit
    def _resident_block_bounds_kernel(
        xyz,
        block_starts,
        block_lengths,
        output,
        BLOCK_ROWS: tl.constexpr,
    ):
        block_position = tl.program_id(0)
        row_offsets = tl.arange(0, BLOCK_ROWS)
        start = tl.load(block_starts + block_position)
        length = tl.load(block_lengths + block_position)
        mask = row_offsets < length
        rows = start + row_offsets

        for axis in tl.static_range(0, 3):
            values = tl.load(
                xyz + rows * 3 + axis,
                mask=mask,
                other=1.0e20,
            )
            tl.store(output + block_position * 6 + axis, tl.min(values, axis=0))
            values = tl.load(
                xyz + rows * 3 + axis,
                mask=mask,
                other=-1.0e20,
            )
            tl.store(output + block_position * 6 + 3 + axis, tl.max(values, axis=0))

    @triton.jit
    def _unpack_persistent_blocks_kernel(
        source,
        source_starts,
        target_starts,
        row_counts,
        block_ids,
        target_xyz,
        target_scaling,
        target_rotation,
        target_opacity,
        target_features_dc,
        target_features_rest,
        target_global_ids,
        SOURCE_UNIFIED: tl.constexpr,
        BLOCK_ROWS: tl.constexpr,
        COPY_BLOCK_SIZE: tl.constexpr,
    ):
        block_position = tl.program_id(0)
        offsets = tl.program_id(1) * COPY_BLOCK_SIZE + tl.arange(0, COPY_BLOCK_SIZE)
        row_count = tl.load(row_counts + block_position)
        mask = offsets < row_count * 59
        row = offsets // 59
        column = offsets - row * 59
        source_row = tl.load(source_starts + block_position) + row
        target_row = tl.load(target_starts + block_position) + row

        source_column = column
        if SOURCE_UNIFIED:
            source_column = tl.where(
                (column >= 3) & (column < 10), column + 1, source_column
            )
            source_column = tl.where(column == 10, 3, source_column)
        value = tl.load(
            source + source_row * 59 + source_column,
            mask=mask,
            other=0.0,
        )

        xyz_mask = mask & (column < 3)
        scaling_mask = mask & (column >= 3) & (column < 6)
        rotation_mask = mask & (column >= 6) & (column < 10)
        opacity_mask = mask & (column == 10)
        dc_mask = mask & (column >= 11) & (column < 14)
        rest_mask = mask & (column >= 14)
        tl.store(target_xyz + target_row * 3 + column, value, mask=xyz_mask)
        tl.store(
            target_scaling + target_row * 3 + (column - 3),
            value,
            mask=scaling_mask,
        )
        tl.store(
            target_rotation + target_row * 4 + (column - 6),
            value,
            mask=rotation_mask,
        )
        tl.store(target_opacity + target_row, value, mask=opacity_mask)
        tl.store(
            target_features_dc + target_row * 3 + (column - 11),
            value,
            mask=dc_mask,
        )
        tl.store(
            target_features_rest + target_row * 45 + (column - 14),
            value,
            mask=rest_mask,
        )

        global_mask = mask & (column == 0)
        block_id = tl.load(block_ids + block_position)
        tl.store(
            target_global_ids + target_row,
            block_id * BLOCK_ROWS + row,
            mask=global_mask,
        )


class _LoadTiming:
    """Generation-local timing, frozen before pooled CUDA events are reused."""

    def __init__(self, start, end):
        self.start, self.end = start, end
        self._elapsed_ms = None

    def freeze(self):
        if self._elapsed_ms is None:
            self.end.synchronize()
            self._elapsed_ms = float(self.start.elapsed_time(self.end))
        return self._elapsed_ms

    def synchronize(self):
        self.freeze()

    def query(self):
        return self._elapsed_ms is not None or self.end.query()

    def elapsed_time(self, other):
        return self.freeze()


class _LoadTimings:
    def __init__(self, timings):
        self.timings = timings

    def synchronize(self):
        for timing in self.timings:
            timing.synchronize()

    def query(self):
        return all(timing.query() for timing in self.timings)

    def elapsed_time(self, other):
        return sum(timing.freeze() for timing in self.timings)


def _host_empty(shape, dtype):
    try:
        return torch.empty(shape, dtype=dtype, pin_memory=True)
    except RuntimeError:
        return torch.empty(shape, dtype=dtype)


class _PersistentLoadLeaseSlot:
    def __init__(self):
        self.packed_cpu = None
        self.aux_cpu = None
        self.aux_gpu = None
        self.is_pinned = False
        self.start_event = torch.cuda.Event(enable_timing=True)
        self.end_event = torch.cuda.Event(enable_timing=True)
        self.in_use = False
        self.sequence = -1
        self.timing = None

    @property
    def host_bytes(self):
        return sum(t.numel() * t.element_size()
                   for t in (self.packed_cpu, self.aux_cpu) if t is not None)


class _PersistentLoadLeasePool:
    def __init__(self, device, max_slots=2, max_host_bytes=256 * 1024 * 1024):
        if max_slots < 1 or max_host_bytes < max_slots * 8:
            raise ValueError("Invalid H2D lease pool limits")
        self.device = device
        self.max_slots = max_slots
        self.max_host_bytes = max_host_bytes
        self.slots = []
        self.sequence = 0

    @property
    def slot_host_bytes(self):
        return self.max_host_bytes // self.max_slots

    def borrow(self, rows, aux_count):
        borrow_start = diag.start()
        if rows * 59 * 4 + aux_count * 8 > self.slot_host_bytes:
            raise ValueError("H2D chunk exceeds host lease budget")
        slot = next((s for s in self.slots
                     if not s.in_use or s.end_event.query()), None)
        if slot is None and len(self.slots) < self.max_slots:
            slot = _PersistentLoadLeaseSlot()
            self.slots.append(slot)
        if slot is None:
            slot = min(self.slots, key=lambda s: s.sequence)
            t = diag.start()
            slot.end_event.synchronize()
            diag.end("param.slot_sync", t)
        if slot.timing is not None:
            t = diag.start()
            slot.timing.freeze()
            diag.end("param.event_retire", t)
        old_rows = 0 if slot.packed_cpu is None else slot.packed_cpu.shape[0]
        old_aux = 0 if slot.aux_cpu is None else slot.aux_cpu.numel()
        target_rows, target_aux = max(rows, old_rows), max(aux_count, old_aux)
        if target_rows * 236 + target_aux * 8 > self.slot_host_bytes:
            # Retire completed storage before allocating the new bounded shape.
            slot.packed_cpu = slot.aux_cpu = slot.aux_gpu = None
            target_rows, target_aux = rows, aux_count
        if slot.packed_cpu is None or target_rows > old_rows:
            t = diag.start()
            slot.packed_cpu = None
            diag.end("param.drop_host_ref", t, size=old_rows * 236)
            t = diag.start()
            slot.packed_cpu = _host_empty((target_rows, 59), torch.float32)
            slot.is_pinned = bool(slot.packed_cpu.is_pinned())
            diag.end("param.alloc_pinned" if slot.is_pinned else "param.alloc_cpu",
                     t, size=target_rows * 236, span=True)
        elif borrow_start and rows:
            diag.end("param.reused_slot", borrow_start, size=rows * 236)
        if slot.aux_cpu is None or target_aux > old_aux:
            t = diag.start()
            slot.aux_cpu = slot.aux_gpu = None
            slot.aux_cpu = _host_empty((target_aux,), torch.long)
            slot.aux_gpu = torch.empty(target_aux, dtype=torch.long, device=self.device)
            diag.end("param.aux_replace", t, size=target_aux * 8)
        slot.in_use = False
        slot.sequence = self.sequence
        self.sequence += 1
        diag.end("param.borrow", borrow_start, size=rows * 236, span=True)
        return slot

    def submit(self, slot):
        slot.in_use = True
        slot.timing = _LoadTiming(slot.start_event, slot.end_event)
        return slot.timing


class PendingBlockBounds:
    """Compact per-block bounds awaiting one asynchronous D2H copy."""

    def __init__(self, block_ids, cpu_bounds, ready_event, gpu_bounds=None):
        self.block_ids = list(block_ids)
        self.cpu_bounds = cpu_bounds
        self.ready_event = ready_event
        self.gpu_bounds = gpu_bounds

    def wait(self) -> Tuple[List[int], torch.Tensor]:
        self.ready_event.synchronize()
        return self.block_ids, self.cpu_bounds


class PendingBlockWriteback:
    """One batched GPU-to-CPU writeback awaiting a single CUDA event."""

    COMPONENT_ORDER = (
        'xyz',
        'scaling',
        'rotation',
        'opacity',
        'features_dc',
        'features_rest',
    )

    def __init__(
        self,
        plans,
        packed_cpu,
        start_event,
        ready_event,
        block_versions=None,
        origin_iteration=None,
        block_origin_iterations=None,
        release_event=None,
        gpu_refs=None,
        generation=0,
    ):
        self.generation = int(generation)
        self._gpu_elapsed_ms: Optional[float] = None
        self._released = False
        self.plans = plans
        self.packed_cpu = packed_cpu
        self.start_event = start_event
        self.ready_event = ready_event
        self.block_versions = {
            int(block_id): int(version)
            for block_id, version in (block_versions or {}).items()
        }
        self.block_origin_iterations = {
            int(block_id): int(iteration)
            for block_id, iteration in (block_origin_iterations or {}).items()
        }
        if origin_iteration is not None:
            for block_id, _ in plans:
                self.block_origin_iterations.setdefault(
                    int(block_id),
                    int(origin_iteration),
                )
        origins = set(self.block_origin_iterations.values())
        self.origin_iteration = next(iter(origins)) if len(origins) == 1 else None
        self.release_event = release_event
        self.gpu_refs = list(gpu_refs or [])
        self._result = None
        self._wait_lock = threading.RLock()

    @property
    def block_ids(self) -> List[int]:
        return [int(block_id) for block_id, _ in self.plans]

    def wait_gpu(self) -> None:
        with self._wait_lock:
            if self._gpu_elapsed_ms is None:
                if self._released:
                    raise RuntimeError("Writeback lease has been released")
                self.ready_event.synchronize()
                self._gpu_elapsed_ms = float(self.start_event.elapsed_time(self.ready_event))

    def gpu_elapsed_ms(self) -> float:
        self.wait_gpu()
        return self._gpu_elapsed_ms

    def wait(self) -> Dict[int, torch.Tensor]:
        if self._result is not None:
            return self._result
        with self._wait_lock:
            if self._result is not None:
                return self._result
            self.wait_gpu()
            result: Dict[int, torch.Tensor] = {}
            offset = 0
            for block_id, row_count in self.plans:
                result[block_id] = self.packed_cpu[offset:offset + row_count]
                offset += row_count
            self._result = result
        return result

    def release(self) -> None:
        with self._wait_lock:
            if self._released:
                return
            self.wait_gpu()
            self._released = True
            self.start_event = self.ready_event = None
            self.gpu_refs.clear()
            if self.release_event is not None:
                self.release_event.set()


class GPUWorkingSet:
    """
    Manages GPU working set for pure SSD/Tide training.
    
    This manages all per-Gaussian parameters in the current resident set:
    - Geometry: xyz(3), scaling(3), rotation(4), opacity(1) = 11 dims
    - SH: features_dc(3), features_rest(45) = 48 dims
    - Total: 59 dims per Gaussian
    
    Responsibilities:
    1. Load visible blocks from RAM cache to GPU (all 59 dims)
    2. Maintain GPU tensors for current iteration only
    3. Writeback updated parameters to RAM cache after optimizer step
    
    Block-level resident retention:
    - Track blocks from previous iteration
    - Retain overlapping blocks on GPU when the backend permits it
    - Only load new cold blocks from RAM
    """
    
    def __init__(
        self,
        num_total_gaussians: int,
        block_size: int,
        device: str = 'cuda',
        verbose: bool = False,
    ):
        """
        Initialize GPU working set manager.
        
        Args:
            num_total_gaussians: Total number of Gaussians in the scene
            block_size: Number of Gaussians per block
            device: Target device (usually 'cuda')
            verbose: Print routine working-set lifecycle messages
        """
        self._layout_version: int = 0
        self.num_total = num_total_gaussians
        self.block_size = block_size
        self.device = torch.device(device)
        self.num_blocks = (num_total_gaussians + block_size - 1) // block_size
        self.verbose = bool(verbose)
        
        # ====================================================================
        # The GPU working set holds all parameter types for resident blocks.
        # ====================================================================
        # Geometry parameters on GPU (loaded block-wise)
        self.gpu_xyz: Optional[torch.Tensor] = None          # (M, 3)
        self.gpu_scaling: Optional[torch.Tensor] = None      # (M, 3)
        self.gpu_rotation: Optional[torch.Tensor] = None     # (M, 4)
        self.gpu_opacity: Optional[torch.Tensor] = None      # (M, 1)
        
        # SH features on GPU (loaded block-wise)
        self.gpu_features_dc: Optional[torch.Tensor] = None   # (M, 3)
        self.gpu_features_rest: Optional[torch.Tensor] = None # (M, 45)
        
        # ====================================================================
        # [RESIDENT OVERLAP TRACKING] Track previous iteration's blocks.
        # Historical stat keys still use "hotspot" for compatibility.
        # ====================================================================
        self.previous_blocks: List[int] = []  # Blocks from last iteration
        self.previous_block_data: Dict[int, Dict[str, torch.Tensor]] = {}  # block_id -> {params}
        self.hotspot_stats = {
            'total_iterations': 0,
            'total_blocks_loaded': 0,
            'total_blocks_retained': 0,
            'total_blocks_cold': 0,
        }
        
        # Mapping: block_id -> slice in GPU tensor
        self.block_to_gpu_slice: Dict[int, slice] = {}
        
        # Currently loaded block IDs
        self.loaded_blocks: List[int] = []
        
        # Global index mapping (GPU local index -> global Gaussian ID)
        self.local_to_global_idx: Optional[torch.Tensor] = None

        # Compact block-start lookup: O(num_blocks) instead of O(N)
        self._block_starts: Optional[torch.Tensor] = None

        # The distributed path keeps rank-local blocks in stable GPU slots.
        self._persistent_slot_capacity = 0
        self._persistent_block_to_slot: Dict[int, int] = {}
        self._persistent_free_slots: List[int] = []

        self._writeback_stream = torch.cuda.Stream(device=self.device)
        # Persistent resident materialization has its own stream.  The caller
        # waits on the returned ready_event before binding the tensors to the
        # training stream, so H2D/unpack can overlap CPU planning and cache I/O.
        self._load_stream = torch.cuda.Stream(device=self.device)
        self._writeback_staging_slots: List[Optional[torch.Tensor]] = [None, None]
        self._writeback_gpu_staging_slots: List[Optional[torch.Tensor]] = [None, None]
        self._writeback_staging_capacities = [0, 0]
        self._writeback_slot_available = [threading.Event(), threading.Event()]
        for available in self._writeback_slot_available:
            available.set()
        self._next_writeback_slot = 0
        self._load_lease_pool = _PersistentLoadLeasePool(self.device)
        self._writeback_resources = [_PersistentLoadLeaseSlot() for _ in range(2)]
        self._writeback_generations = [0, 0]
        self.writeback_stats = {
            'batched_writebacks': 0,
            'batched_writeback_blocks': 0,
            'batched_writeback_rows': 0,
            'async_d2h_calls': 0,
            'pinned_staging_bytes': 0,
            'pinned_staging': False,
            'bounds_updates': 0,
        }
        
        self._log(f"[GPUWorkingSet] Initialized for {num_total_gaussians:,} Gaussians")
        self._log(f"[GPUWorkingSet] Block size: {block_size:,}, Total blocks: {self.num_blocks}")
        self._log("[GPUWorkingSet] Managing all parameters (geometry + SH = 59 dims)")

    @property
    def layout_version(self) -> int:
        return self._layout_version

    def bump_layout_version(self) -> int:
        self._layout_version += 1
        return self._layout_version

    def _log(self, message: str) -> None:
        if self.verbose:
            print(message)

    def refresh_topology(self, num_total_gaussians: int):
        """Refresh total-count metadata after densification/pruning changes topology."""
        num_total_gaussians = int(num_total_gaussians)
        if num_total_gaussians == self.num_total:
            return
        self.num_total = num_total_gaussians
        self.num_blocks = (self.num_total + self.block_size - 1) // self.block_size
        self.clear()
        self.previous_blocks.clear()
        self.previous_block_data.clear()
        self._log(
            f"[GPUWorkingSet] Topology refreshed: num_total={self.num_total:,}, total_blocks={self.num_blocks}"
        )

    def _rebuild_block_starts(self) -> None:
        """Rebuild the compact block-start lookup from block_to_gpu_slice."""
        self._block_starts = torch.full(
            (self.num_blocks,), -1, dtype=torch.long, device=self.device,
        )
        valid_items = [
            (int(block_id), int(block_slice.start))
            for block_id, block_slice in self.block_to_gpu_slice.items()
            if 0 <= int(block_id) < self.num_blocks
        ]
        if valid_items:
            mapping = torch.tensor(valid_items, dtype=torch.long, device=self.device)
            self._block_starts.index_copy_(0, mapping[:, 0], mapping[:, 1])

    def global_to_local(self, global_ids: torch.Tensor) -> torch.Tensor:
        """Map global Gaussian IDs to working-set-local indices.

        Uses the compact O(num_blocks) block_starts lookup instead of
        an O(N) tensor — saving ~8 GB VRAM at 1 B Gaussians.
        Returns -1 for IDs not in the current working set.
        """
        if self._block_starts is None:
            self._rebuild_block_starts()
        num_blocks = self._block_starts.shape[0]
        block_ids = torch.div(global_ids, self.block_size, rounding_mode='floor')
        within_block = global_ids - block_ids * self.block_size
        safe_block_ids = block_ids.clamp(0, num_blocks - 1)
        starts = self._block_starts[safe_block_ids]
        invalid = (block_ids != safe_block_ids) | (starts < 0)
        local_ids = starts + within_block
        local_ids[invalid] = -1
        return local_ids

    def load_visible_blocks(
        self,
        visible_block_ids: List[int],
        geometry_cache: Dict[str, torch.Tensor],
        sh_cache: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Load visible blocks from RAM cache to GPU working set.
        
        This loads all parameters, not just SH:
        - Geometry: xyz, scaling, rotation, opacity (from separate tensors)
        - SH: features_dc, features_rest (from concatenated cache)
        
        Args:
            visible_block_ids: List of block IDs to load
            geometry_cache: Dict with keys ['xyz', 'scaling', 'rotation', 'opacity']
                           Each value is a CPU tensor (N, dim)
            sh_cache: Full SH parameter cache in RAM (N, 48) with DC + Rest
            
        Returns:
            Dict of GPU tensors: {
                'xyz': (M, 3),
                'scaling': (M, 3),
                'rotation': (M, 4),
                'opacity': (M, 1),
                'features_dc': (M, 3),
                'features_rest': (M, 45)
            }
        """
        if len(visible_block_ids) == 0:
            raise ValueError("No visible blocks to load!")

        # Topology may change after densification/pruning; trust current source tensors.
        inferred_num_total = min(
            int(geometry_cache['xyz'].shape[0]),
            int(geometry_cache['scaling'].shape[0]),
            int(geometry_cache['rotation'].shape[0]),
            int(geometry_cache['opacity'].shape[0]),
            int(sh_cache.shape[0]),
        )
        layout_before = self.layout_version
        self.refresh_topology(inferred_num_total)
        
        # Clear previous working set
        self._clear_storage()
        
        if self.layout_version == layout_before:
            self.bump_layout_version()

        # Collect Gaussian IDs for all visible blocks
        all_gaussian_ids = []
        for block_id in sorted(visible_block_ids):
            start_idx = block_id * self.block_size
            end_idx = min(start_idx + self.block_size, self.num_total)
            all_gaussian_ids.extend(range(start_idx, end_idx))
        
        all_gaussian_ids = np.array(all_gaussian_ids, dtype=np.int64)
        num_visible = len(all_gaussian_ids)
        
        # ====================================================================
        # Extract visible parameters from RAM caches (CPU)
        # ====================================================================
        # Geometry parameters (4 separate tensors)
        xyz_cpu = geometry_cache['xyz'][all_gaussian_ids]          # (M, 3)
        scaling_cpu = geometry_cache['scaling'][all_gaussian_ids]  # (M, 3)
        rotation_cpu = geometry_cache['rotation'][all_gaussian_ids]  # (M, 4)
        opacity_cpu = geometry_cache['opacity'][all_gaussian_ids]  # (M, 1)
        
        # SH parameters (concatenated: DC + Rest)
        sh_params_cpu = sh_cache[all_gaussian_ids]  # (M, 48)
        features_dc_cpu = sh_params_cpu[:, :3]       # (M, 3)
        features_rest_cpu = sh_params_cpu[:, 3:48]   # (M, 45)
        
        # ====================================================================
        # Transfer to GPU (non-blocking since caches are pinned)
        # ====================================================================
        self.gpu_xyz = xyz_cpu.to(self.device, non_blocking=True)
        self.gpu_scaling = scaling_cpu.to(self.device, non_blocking=True)
        self.gpu_rotation = rotation_cpu.to(self.device, non_blocking=True)
        self.gpu_opacity = opacity_cpu.to(self.device, non_blocking=True)
        
        self.gpu_features_dc = features_dc_cpu.to(self.device, non_blocking=True)
        self.gpu_features_rest = features_rest_cpu.to(self.device, non_blocking=True)
        
        # Store mapping
        self.loaded_blocks = sorted(set(int(block_id) for block_id in visible_block_ids if 0 <= int(block_id) < self.num_blocks))
        self.local_to_global_idx = torch.from_numpy(all_gaussian_ids).to(self.device)
        
        # Build block-to-slice mapping
        offset = 0
        for block_id in self.loaded_blocks:
            start_idx = block_id * self.block_size
            end_idx = min(start_idx + self.block_size, self.num_total)
            block_len = end_idx - start_idx
            self.block_to_gpu_slice[block_id] = slice(offset, offset + block_len)
            offset += block_len
        
        # Calculate memory footprint
        # xyz(3) + scaling(3) + rotation(4) + opacity(1) + DC(3) + Rest(45) = 59 floats
        memory_mb = num_visible * 59 * 4 / (1024**2)
        
        self._log(
            f"[GPUWorkingSet] Loaded {len(visible_block_ids)} blocks "
            f"({num_visible:,} Gaussians, {memory_mb:.2f} MB on GPU)"
        )
        self._log("[GPUWorkingSet] All parameters loaded: geometry(11 dims) + SH(48 dims)")
        
        return {
            'xyz': self.gpu_xyz,
            'scaling': self.gpu_scaling,
            'rotation': self.gpu_rotation,
            'opacity': self.gpu_opacity,
            'features_dc': self.gpu_features_dc,
            'features_rest': self.gpu_features_rest
        }

    def _persistent_component_tensors(self) -> Dict[str, torch.Tensor]:
        return {
            'xyz': self.gpu_xyz,
            'scaling': self.gpu_scaling,
            'rotation': self.gpu_rotation,
            'opacity': self.gpu_opacity,
            'features_dc': self.gpu_features_dc,
            'features_rest': self.gpu_features_rest,
        }

    def _ensure_persistent_slot_capacity(self, required_slots: int) -> int:
        if required_slots <= self._persistent_slot_capacity:
            return 0

        old_capacity = self._persistent_slot_capacity
        target_capacity = max(required_slots, max(1, old_capacity * 2))
        target_rows = target_capacity * self.block_size
        old_rows = old_capacity * self.block_size
        old_tensors = self._persistent_component_tensors()
        specs = {
            'xyz': 3,
            'scaling': 3,
            'rotation': 4,
            'opacity': 1,
            'features_dc': 3,
            'features_rest': 45,
        }
        new_tensors = {
            name: torch.empty(
                (target_rows, width),
                dtype=torch.float32,
                device=self.device,
            )
            for name, width in specs.items()
        }
        new_global_ids = torch.full(
            (target_rows,),
            -1,
            dtype=torch.long,
            device=self.device,
        )
        if old_rows:
            with torch.no_grad():
                for name, tensor in new_tensors.items():
                    tensor[:old_rows].copy_(old_tensors[name].detach())
                new_global_ids[:old_rows].copy_(self.local_to_global_idx)

        self.gpu_xyz = new_tensors['xyz']
        self.gpu_scaling = new_tensors['scaling']
        self.gpu_rotation = new_tensors['rotation']
        self.gpu_opacity = new_tensors['opacity']
        self.gpu_features_dc = new_tensors['features_dc']
        self.gpu_features_rest = new_tensors['features_rest']
        self.local_to_global_idx = new_global_ids
        free_slots = set(self._persistent_free_slots)
        free_slots.update(range(old_capacity, target_capacity))
        self._persistent_free_slots = sorted(free_slots, reverse=True)
        self._persistent_slot_capacity = target_capacity
        return target_capacity - old_capacity

    @staticmethod
    def _block_layout_columns(layout) -> Dict[str, slice]:
        from storage.block_reader import BlockLayout

        if layout == BlockLayout.UNIFIED:
            return {
                'xyz': slice(0, 3),
                'opacity': slice(3, 4),
                'scaling': slice(4, 7),
                'rotation': slice(7, 11),
                'features_dc': slice(11, 14),
                'features_rest': slice(14, 59),
            }
        if layout == BlockLayout.CACHE:
            return {
                'xyz': slice(0, 3),
                'scaling': slice(3, 6),
                'rotation': slice(6, 10),
                'opacity': slice(10, 11),
                'features_dc': slice(11, 14),
                'features_rest': slice(14, 59),
            }
        raise ValueError(f'Unsupported block layout: {layout!r}')

    def _upload_long_vector(self, load_slot, name, values, *, stream):
        # All auxiliary vectors for a lease are packed into one host/GPU pair.
        count = len(values)
        load_slot.aux_cpu[:count].numpy()[:] = values
        load_slot.aux_gpu[:count].copy_(
            load_slot.aux_cpu[:count], non_blocking=bool(load_slot.aux_cpu.is_pinned()),
        )
        return load_slot.aux_gpu[:count]

    def _update_persistent_slots(self, target, enable_retention):
        """Only change slices belonging to released or newly assigned slots."""
        slots = self._persistent_block_to_slot
        free = self._persistent_free_slots
        evicted = slots.keys() - target if enable_retention else set(slots)
        incoming = sorted(target.difference(slots) if enable_retention else target)
        changed = set()
        for block in evicted:
            slot = slots.pop(block)
            changed.add(slot)
            free.append(slot)
            del self.block_to_gpu_slice[block]
        if evicted:
            free.sort(reverse=True)
        for block in incoming:
            if not free:
                raise RuntimeError("Persistent GPU slot allocator exhausted")
            slot = free.pop()
            slots[block] = slot
            changed.add(slot)
            start = slot * self.block_size
            count = min(self.block_size, self.num_total - block * self.block_size)
            self.block_to_gpu_slice[block] = slice(start, start + count)
        if changed:
            self._block_starts = None  # global_to_local builds this lazily.
        rows = len(target) * self.block_size
        if self.num_blocks - 1 in target:
            rows -= self.num_blocks * self.block_size - self.num_total
        return incoming, sorted(changed), rows

    def _load_visible_blocks_persistent(
        self,
        visible_block_ids: List[int],
        *,
        enable_retention: bool,
        block_reader,
        capture_timeline: bool = False,
        load_stream=None,
        layout_before=None,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, object]]:
        """Materialize a distributed rank working set into stable GPU slots."""

        if layout_before is None:
            layout_before = self.layout_version
        load_stream = load_stream or self._load_stream
        load_start = time.perf_counter()
        target_set = {int(block_id) for block_id in visible_block_ids
                      if 0 <= int(block_id) < self.num_blocks}
        sorted_visible = sorted(target_set)
        if self.gpu_xyz is None:
            empty_widths = {
                'xyz': 3,
                'scaling': 3,
                'rotation': 4,
                'opacity': 1,
                'features_dc': 3,
                'features_rest': 45,
            }
            empty_tensors = {
                name: torch.empty(
                    (0, width),
                    dtype=torch.float32,
                    device=self.device,
                )
                for name, width in empty_widths.items()
            }
            self.gpu_xyz = empty_tensors['xyz']
            self.gpu_scaling = empty_tensors['scaling']
            self.gpu_rotation = empty_tensors['rotation']
            self.gpu_opacity = empty_tensors['opacity']
            self.gpu_features_dc = empty_tensors['features_dc']
            self.gpu_features_rest = empty_tensors['features_rest']
            self.local_to_global_idx = torch.empty(
                (0,), dtype=torch.long, device=self.device
            )

        mapping = diag.start()
        with tide_range("tide.cpu.resident.slot_map"):
            # Evicted slots may still be a source for a queued D2H writeback.
            with tide_range("tide.wait.gpu_writeback"):
                torch.cuda.current_stream(self.device).wait_stream(self._writeback_stream)
            growth_blocks = self._ensure_persistent_slot_capacity(len(target_set))
            incoming_blocks, changed_slots, num_gaussians = self._update_persistent_slots(
                target_set, enable_retention
            )
            if (growth_blocks or changed_slots) and self.layout_version == layout_before:
                self.bump_layout_version()
        diag.end("param.map", mapping, items=len(incoming_blocks))
        foreground_read_ms = 0.0
        h2d_submit_ns = time.perf_counter_ns() if capture_timeline else None
        h2d_bytes = 0
        timings = []
        current_stream = torch.cuda.current_stream(self.device)
        # Keep the D2H -> current -> load dependency, including eviction-only loads.
        pool = self._load_lease_pool
        # Clear only changed slots. Separate bounded leases keep index DMA alive.
        clear_chunk = max(1, pool.slot_host_bytes // 8)
        for offset in range(0, len(changed_slots), clear_chunk):
            values = changed_slots[offset:offset + clear_chunk]
            slot = pool.borrow(0, len(values))
            t = diag.start()
            with torch.cuda.stream(current_stream):
                slot.start_event.record(current_stream)
                slot_ids = self._upload_long_vector(slot, "changed_slots", values, stream=current_stream)
                self.local_to_global_idx.view(
                    self._persistent_slot_capacity, self.block_size,
                ).index_fill_(0, slot_ids, -1)
                slot.end_event.record(current_stream)
            diag.end("param.clear_index", t, size=len(values) * 8, span=True)
            timings.append(pool.submit(slot))

        load_stream.wait_stream(current_stream)

        # A block must fit one lease; larger batches are split at block boundaries.
        bytes_per_block = self.block_size * 236 + 4 * 8
        blocks_per_chunk = pool.slot_host_bytes // bytes_per_block
        if incoming_blocks and blocks_per_chunk < 1:
            raise ValueError("H2D host budget cannot hold one parameter block")
        for offset in range(0, len(incoming_blocks), max(1, blocks_per_chunk)):
            ids = incoming_blocks[offset:offset + blocks_per_chunk]
            row_counts = [min(self.block_size, self.num_total - bid * self.block_size) for bid in ids]
            rows = sum(row_counts)
            slot = pool.borrow(rows, 4 * len(ids))
            packed_cpu = slot.packed_cpu[:rows]
            if diag.active is not None:
                diag.active.sample_pages("param_stage", packed_cpu)
            read_start = time.perf_counter()
            t = diag.start()
            trusted = getattr(block_reader, 'read_batch_trusted', None)
            source_starts = []
            cursor = 0
            for count in row_counts:
                source_starts.append(cursor)
                cursor += count
            with tide_range("tide.cpu.resident.read_batch"):
                if callable(trusted):
                    layout = trusted(ids, out=packed_cpu, expected_rows=row_counts, total_rows=rows)
                else:
                    batch = block_reader.read_batch(ids, out=packed_cpu)
                    if tuple(batch.block_ids) != tuple(ids):
                        raise RuntimeError("BlockReader returned a different persistent materialization order")
                    if (batch.tensor.device.type != 'cpu' or tuple(batch.tensor.shape) != (rows, 59)
                            or batch.tensor.dtype != torch.float32):
                        raise ValueError("Invalid persistent BlockBatch tensor")
                    for bid, count, start in zip(ids, row_counts, source_starts):
                        if batch.block_slices.get(bid) != slice(start, start + count):
                            raise ValueError(f"Invalid persistent block slice for {bid}")
                    # Custom readers may return their own storage; lease the copy.
                    if batch.tensor.data_ptr() != packed_cpu.data_ptr():
                        packed_cpu.copy_(batch.tensor)
                    layout = batch.layout
                    del batch
            diag.end("param.foreground", t, size=rows * 236, items=len(ids), span=True)
            foreground_read_ms += (time.perf_counter() - read_start) * 1000.0
            columns = self._block_layout_columns(layout)
            target_starts = [self.block_to_gpu_slice[bid].start for bid in ids]
            with torch.cuda.stream(load_stream):
                event_begin = diag.start()
                slot.start_event.record(load_stream)
                copy_begin = diag.start()
                packed_gpu = packed_cpu.to(self.device, non_blocking=slot.is_pinned)
                h2d_bytes += rows * 236
                metadata_begin = diag.start()
                metadata = self._upload_long_vector(
                    slot, "unpack", source_starts + target_starts + row_counts + ids, stream=load_stream,
                ).view(4, len(ids))
                unpack_begin = diag.start()
                if triton is not None:
                    from storage.block_reader import BlockLayout
                    _unpack_persistent_blocks_kernel[(len(ids), triton.cdiv(self.block_size * 59, 256))](
                        packed_gpu, *metadata.unbind(0),
                        self.gpu_xyz, self.gpu_scaling, self.gpu_rotation,
                        self.gpu_opacity, self.gpu_features_dc, self.gpu_features_rest,
                        self.local_to_global_idx,
                        SOURCE_UNIFIED=layout == BlockLayout.UNIFIED,
                        BLOCK_ROWS=self.block_size, COPY_BLOCK_SIZE=256, num_warps=4,
                    )
                else:
                    with torch.no_grad():
                        for bid, start, count in zip(ids, source_starts, row_counts):
                            target = self.block_to_gpu_slice[bid]
                            for name, column in columns.items():
                                self._persistent_component_tensors()[name][target].copy_(packed_gpu[start:start + count, column])
                            self.local_to_global_idx[target] = torch.arange(
                                bid * self.block_size, bid * self.block_size + count,
                                dtype=torch.long, device=self.device,
                            )
                event_finish = diag.start()
                slot.end_event.record(load_stream)
                if event_begin:
                    stop = diag.start()
                    d = diag.active
                    d.add("param.event_start", event_begin, copy_begin)
                    d.add("param.upload", copy_begin, metadata_begin, size=rows * 236,
                          items=len(ids), span=True)
                    d.add("param.metadata", metadata_begin, unpack_begin, size=len(ids) * 32)
                    d.add("param.unpack_launch", unpack_begin, event_finish, items=len(ids))
                    d.add("param.event_end", event_finish, stop)
            timings.append(pool.submit(slot))
            del packed_cpu
        if not timings:
            slot = pool.borrow(0, 0)
            with torch.cuda.stream(load_stream):
                slot.start_event.record(load_stream)
                slot.end_event.record(load_stream)
            timings.append(pool.submit(slot))
        timing = _LoadTimings(timings)
        self.loaded_blocks = sorted_visible
        self.previous_blocks = list(sorted_visible)
        hotspot_count = len(sorted_visible) - len(incoming_blocks)
        cold_count = len(incoming_blocks)
        total_count = len(sorted_visible)
        self.hotspot_stats['total_iterations'] += 1
        self.hotspot_stats['total_blocks_loaded'] += total_count
        self.hotspot_stats['total_blocks_retained'] += hotspot_count
        self.hotspot_stats['total_blocks_cold'] += cold_count
        allocated_rows = self._persistent_slot_capacity * self.block_size
        stats = {
            'hotspot_count': hotspot_count,
            'cold_count': cold_count,
            'total_count': total_count,
            'hit_rate': hotspot_count / total_count if total_count else 0.0,
            'memory_mb': allocated_rows * 59 * 4 / (1024 ** 2),
            'num_gaussians': num_gaussians,
            'data_reused_count': hotspot_count,
            'foreground_read_ms': foreground_read_ms,
            'cpu_materialize_ms': max(
                0.0,
                (time.perf_counter() - load_start) * 1000.0 - foreground_read_ms,
            ),
            'h2d_events': (timing, timing),
            'ready_event': slot.end_event,
            'load_stream': load_stream,
            'h2d_submit_ns': h2d_submit_ns,
            'h2d_bytes': h2d_bytes,
            'gpu_slot_capacity_blocks': self._persistent_slot_capacity,
            'gpu_slot_growth_blocks': growth_blocks,
        }
        return self._persistent_component_tensors(), stats
    
    def load_visible_blocks_with_retention(
        self,
        visible_block_ids: List[int],
        active_blocks_ram: Optional[Dict[int, torch.Tensor]] = None,
        enable_retention: bool = True,
        unified_params: 'torch.Tensor | None' = None,
        block_reader: 'Optional[object]' = None,
        allow_gpu_hotspots: bool = False,
        capture_timeline: bool = False,
        load_stream=None,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, int]]:
        """
        Load visible blocks with resident-block overlap reuse.
        
        When safe, retain overlapping blocks from the previous iteration on GPU
        and only load cold blocks from RAM.
        
        Args:
            visible_block_ids: List of block IDs needed for current iteration
            active_blocks_ram: [Fallback] Dict {block_id: tensor(block_size, 59)} from the
                TieredCache prefetch.  Only used when ``block_reader`` is ``None``.
            enable_retention: If True, reuse resident overlap; if False, load all from RAM
            unified_params: [Fallback] Optional _unified_params tensor (N, 59) on CPU pinned
                memory.  Only used when ``block_reader`` is ``None``.
                Layout: xyz(3)|opacity(1)|scaling(3)|rotation(4)|dc(3)|rest(45)
            block_reader: Preferred source for cold-block reads.  Must implement the
                ``BlockReader`` protocol from ``storage.block_reader`` and expose a
                ``layout`` attribute (``BlockLayout.UNIFIED`` or ``BlockLayout.CACHE``).
                When provided, it supersedes both older parameters.
            allow_gpu_hotspots: Preserve overlapping GPU blocks while using the
                block reader for cold blocks. The caller must flush dirty evictions.
            load_stream: Optional CUDA stream for H2D/unpack submission. When
                omitted, the manager's persistent load stream is used.
            
        Returns:
            Tuple of:
            - Dict of GPU tensors: {xyz, scaling, rotation, opacity, features_dc, features_rest}
            - Stats dict with existing names: {hotspot_count, cold_count, total_count, hit_rate}
        """
        layout_before = self.layout_version
        load_start = time.perf_counter()
        foreground_read_ms = 0.0
        # Topology may change after densification/pruning; trust whichever source
        # reports the current total count.
        if block_reader is not None:
            self.refresh_topology(int(block_reader.total_gaussians))
        elif unified_params is not None:
            self.refresh_topology(int(unified_params.shape[0]))

        if allow_gpu_hotspots and block_reader is not None:
            return self._load_visible_blocks_persistent(
                visible_block_ids,
                enable_retention=enable_retention,
                block_reader=block_reader,
                capture_timeline=capture_timeline,
                load_stream=load_stream,
                layout_before=layout_before,
            )

        if self.layout_version == layout_before:
            self.bump_layout_version()

        visible_set = set(int(block_id) for block_id in visible_block_ids if 0 <= int(block_id) < self.num_blocks)
        previous_set = set(self.previous_blocks)
        
        # ====================================================================
        # [ERROR HANDLING] Check for empty visible blocks
        # ====================================================================
        if len(visible_block_ids) == 0:
            # Return empty tensors
            print("[GPUWorkingSet WARNING] visible_block_ids is empty! Returning empty working set.")
            self.gpu_xyz = torch.empty(0, 3, device=self.device, dtype=torch.float32)
            self.gpu_scaling = torch.empty(0, 3, device=self.device, dtype=torch.float32)
            self.gpu_rotation = torch.empty(0, 4, device=self.device, dtype=torch.float32)
            self.gpu_opacity = torch.empty(0, 1, device=self.device, dtype=torch.float32)
            self.gpu_features_dc = torch.empty(0, 3, device=self.device, dtype=torch.float32)
            self.gpu_features_rest = torch.empty(0, 45, device=self.device, dtype=torch.float32)
            
            self.loaded_blocks = []
            self.local_to_global_idx = torch.empty(0, dtype=torch.long, device=self.device)
            self.previous_blocks = []
            self.block_to_gpu_slice.clear()
            self._block_starts = None
            
            stats = {
                'hotspot_count': 0,
                'cold_count': 0,
                'total_count': 0,
                'hit_rate': 0.0,
                'memory_mb': 0.0,
                'num_gaussians': 0,
            }
            
            return {
                'xyz': self.gpu_xyz,
                'scaling': self.gpu_scaling,
                'rotation': self.gpu_rotation,
                'opacity': self.gpu_opacity,
                'features_dc': self.gpu_features_dc,
                'features_rest': self.gpu_features_rest
            }, stats
        
        # ====================================================================
        # Compute resident overlap and cold (new) blocks.
        # ====================================================================
        if enable_retention and len(previous_set) > 0:
            hotspot_blocks = list(visible_set & previous_set)  # Blocks resident from last iter
            cold_blocks = list(visible_set - previous_set)     # New blocks to load from RAM
        else:
            # First iteration or retention disabled: load everything
            hotspot_blocks = []
            cold_blocks = list(visible_set)
        
        hotspot_count = len(hotspot_blocks)
        cold_count = len(cold_blocks)
        total_count = len(visible_block_ids)
        hit_rate = hotspot_count / total_count if total_count > 0 else 0.0
        
        # Update statistics
        self.hotspot_stats['total_iterations'] += 1
        self.hotspot_stats['total_blocks_loaded'] += total_count
        self.hotspot_stats['total_blocks_retained'] += hotspot_count
        self.hotspot_stats['total_blocks_cold'] += cold_count
        
        # ====================================================================
        # STEP 1: Prepare direct-reuse data references
        # ====================================================================
        # Direct-reuse path: GPU tensors contain correct post-update values,
        #   so references can be reused without an extra CPU->GPU copy.
        # BlockReader-backed release path: the CPU cache is the inter-iteration
        #   handoff point after writeback, so re-read from the CPU-side source.
        #
        # We treat every BlockReader-backed flow as CPU-cache-backed for direct
        # GPU reuse purposes: the canonical CPU tensor (either a fallback
        # unified_params slice or a TieredCache entry) is the source of truth
        # between iterations.
        ssd_mode = (block_reader is not None) or (unified_params is not None)
        can_use_gpu_hotspots = (
            (not ssd_mode or allow_gpu_hotspots)
            and hotspot_count > 0
            and self.gpu_xyz is not None
        )
        
        # Save old state references (no clone!) for zero-copy resident reuse.
        if can_use_gpu_hotspots:
            old_block_to_gpu_slice = dict(self.block_to_gpu_slice)
            old_gpu_xyz = self.gpu_xyz
            old_gpu_scaling = self.gpu_scaling
            old_gpu_rotation = self.gpu_rotation
            old_gpu_opacity = self.gpu_opacity
            old_gpu_features_dc = self.gpu_features_dc
            old_gpu_features_rest = self.gpu_features_rest
        else:
            old_block_to_gpu_slice = {}
        
        # ====================================================================
        # STEP 2: Clear old working set mapping (data preserved via refs above)
        # ====================================================================
        self.block_to_gpu_slice.clear()
        
        # ====================================================================
        # STEP 3: Build new tensors with correct ordering
        # ====================================================================
        # Sort visible blocks for deterministic ordering
        sorted_visible = sorted(visible_block_ids)
        
        # Compute total Gaussians in new working set
        new_local_to_global = []
        for block_id in sorted_visible:
            start_idx = block_id * self.block_size
            end_idx = min(start_idx + self.block_size, self.num_total)
            new_local_to_global.extend(range(start_idx, end_idx))
        
        num_new_gaussians = len(new_local_to_global)
        
        # Allocate new GPU tensors
        h2d_start_event = torch.cuda.Event(enable_timing=True)
        h2d_end_event = torch.cuda.Event(enable_timing=True)
        h2d_start_event.record()
        new_xyz = torch.empty(num_new_gaussians, 3, device=self.device, dtype=torch.float32)
        new_scaling = torch.empty(num_new_gaussians, 3, device=self.device, dtype=torch.float32)
        new_rotation = torch.empty(num_new_gaussians, 4, device=self.device, dtype=torch.float32)
        new_opacity = torch.empty(num_new_gaussians, 1, device=self.device, dtype=torch.float32)
        new_features_dc = torch.empty(num_new_gaussians, 3, device=self.device, dtype=torch.float32)
        new_features_rest = torch.empty(num_new_gaussians, 45, device=self.device, dtype=torch.float32)
        
        # ====================================================================
        # STEP 4: Fill tensors - resident overlap from GPU, cold from CPU source
        # ====================================================================
        # Batch-resolve all cold blocks up front via the BlockReader (if provided).
        # This lets TieredCacheBlockReader do one prefetch() call per iteration
        # instead of incurring cache_lock acquisition per block.
        cold_blocks_source: Optional[Dict[int, torch.Tensor]] = None
        cold_source_layout = None
        if block_reader is not None:
            from storage.block_reader import BlockLayout
            cold_source_layout = block_reader.layout
            cold_ids_for_reader = [
                bid for bid in sorted_visible
                if not (can_use_gpu_hotspots and bid in old_block_to_gpu_slice)
            ]
            read_start = time.perf_counter()
            with tide_range("tide.cpu.resident.cache_fetch"):
                cold_blocks_source = block_reader.read_blocks(cold_ids_for_reader)
            foreground_read_ms = (time.perf_counter() - read_start) * 1000.0

        offset = 0
        for block_id in sorted_visible:
            start_idx = block_id * self.block_size
            end_idx = min(start_idx + self.block_size, self.num_total)
            block_len = end_idx - start_idx
            s = slice(offset, offset + block_len)
            
            if can_use_gpu_hotspots and block_id in old_block_to_gpu_slice:
                # ============================================================
                # DIRECT OVERLAP REUSE: Copy from retained GPU data.
                # Post-update values are correct -> saves CPU->GPU bandwidth.
                # Zero-copy: reference old tensor slice, no intermediate clone
                # ============================================================
                old_s = old_block_to_gpu_slice[block_id]
                new_xyz[s] = old_gpu_xyz[old_s]
                new_scaling[s] = old_gpu_scaling[old_s]
                new_rotation[s] = old_gpu_rotation[old_s]
                new_opacity[s] = old_gpu_opacity[old_s]
                new_features_dc[s] = old_gpu_features_dc[old_s]
                new_features_rest[s] = old_gpu_features_rest[old_s]
            elif cold_blocks_source is not None and block_id in cold_blocks_source:
                # ============================================================
                # COLD via BlockReader: layout determined by reader backend.
                # UnifiedParamsBlockReader  -> xyz | opacity | scale | rot | dc | rest
                # TieredCacheBlockReader    -> xyz | scale   | rot   | opacity | dc | rest
                # ============================================================
                block_tensor = cold_blocks_source[block_id][:block_len]
                with tide_range("tide.gpu.transfer.h2d"):
                    src_gpu = block_tensor.to(self.device, non_blocking=True)
                from storage.block_reader import BlockLayout  # local import avoids cold-path import cost
                if cold_source_layout == BlockLayout.UNIFIED:
                    new_xyz[s] = src_gpu[:, 0:3]
                    new_opacity[s] = src_gpu[:, 3:4]
                    new_scaling[s] = src_gpu[:, 4:7]
                    new_rotation[s] = src_gpu[:, 7:11]
                    new_features_dc[s] = src_gpu[:, 11:14]
                    new_features_rest[s] = src_gpu[:, 14:59]
                else:  # BlockLayout.CACHE
                    new_xyz[s] = src_gpu[:, 0:3]
                    new_scaling[s] = src_gpu[:, 3:6]
                    new_rotation[s] = src_gpu[:, 6:10]
                    new_opacity[s] = src_gpu[:, 10:11]
                    new_features_dc[s] = src_gpu[:, 11:14]
                    new_features_rest[s] = src_gpu[:, 14:59]
            elif unified_params is not None:
                # [Fallback] Read directly from unified_params (CPU pinned)
                # Layout: xyz(3)|opacity(1)|scaling(3)|rotation(4)|dc(3)|rest(45)
                src = unified_params.data[start_idx:end_idx]
                with tide_range("tide.gpu.transfer.h2d"):
                    src_gpu = src.to(self.device, non_blocking=True)
                new_xyz[s] = src_gpu[:, 0:3]
                new_opacity[s] = src_gpu[:, 3:4]
                new_scaling[s] = src_gpu[:, 4:7]
                new_rotation[s] = src_gpu[:, 7:11]
                new_features_dc[s] = src_gpu[:, 11:14]
                new_features_rest[s] = src_gpu[:, 14:59]
            elif active_blocks_ram is not None and block_id in active_blocks_ram:
                # [Fallback] From TieredCache-style dict; cache layout.
                block_tensor = active_blocks_ram[block_id]  # (block_size, 59) CPU
                with tide_range("tide.gpu.transfer.h2d"):
                    block_gpu = block_tensor[:block_len].to(self.device, non_blocking=True)
                new_xyz[s] = block_gpu[:, 0:3]
                new_scaling[s] = block_gpu[:, 3:6]
                new_rotation[s] = block_gpu[:, 6:10]
                new_opacity[s] = block_gpu[:, 10:11]
                new_features_dc[s] = block_gpu[:, 11:14]
                new_features_rest[s] = block_gpu[:, 14:59]
            else:
                # Block unavailable from every source — fill with zeros.
                new_xyz[s].zero_()
                new_scaling[s].zero_()
                new_rotation[s].zero_()
                new_opacity[s].zero_()
                new_features_dc[s].zero_()
                new_features_rest[s].zero_()
                print(f"[WARNING] Block {block_id} not reachable via any source (reader/unified_params/active_blocks_ram)")
            
            # Record slice mapping
            self.block_to_gpu_slice[block_id] = s
            offset += block_len
        h2d_end_event.record()
        
        # ====================================================================
        # STEP 4.5: Ensure DMA transfers complete before GPU kernels read data
        # ====================================================================
        # The .to(device, non_blocking=True) calls above issue H2D DMA on the
        # *default* CUDA stream.  All subsequent compute kernels (calculate_filters,
        # gsplat render) also run on the default stream, so CUDA stream ordering
        # already guarantees they will not read stale data — no explicit sync needed.
        #
        # Earlier CPU-side optimizer experiments could race with DMA reads from
        # pinned pages. The release path uses GPUResidentAdam and staged
        # writeback, so the CPU unified table is not updated concurrently here.
        #
        # torch.cuda.synchronize() is therefore NOT needed for correctness and
        # would serialize the CPU/GPU pipeline (~0.5-1 ms per call, adds up).
        # We keep a gated version for defensive debugging: set the env var
        #     FLEX3DGS_SYNC_DMA=1
        # to force a device-wide sync after every DMA batch.
        import os
        if os.environ.get('FLEX3DGS_SYNC_DMA', '0') == '1':
            torch.cuda.synchronize()
        
        # ====================================================================
        # STEP 5: Update manager state
        # ====================================================================
        self.gpu_xyz = new_xyz
        self.gpu_scaling = new_scaling
        self.gpu_rotation = new_rotation
        self.gpu_opacity = new_opacity
        self.gpu_features_dc = new_features_dc
        self.gpu_features_rest = new_features_rest
        
        self.loaded_blocks = sorted_visible
        self.local_to_global_idx = torch.tensor(new_local_to_global, dtype=torch.long, device=self.device)
        self._rebuild_block_starts()
        
        # Record for next iteration's retention
        self.previous_blocks = sorted_visible.copy()
        
        # Free old tensor references (allow GC of previous iteration's GPU data)
        if can_use_gpu_hotspots:
            del old_gpu_xyz, old_gpu_scaling, old_gpu_rotation, old_gpu_opacity
            del old_gpu_features_dc, old_gpu_features_rest
            del old_block_to_gpu_slice
        
        # Calculate memory footprint
        memory_mb = num_new_gaussians * 59 * 4 / (1024**2)
        
        # Return stats for logging
        # In the BlockReader release path, hotspot_count reflects locality for
        # monitoring even when data is re-read from the CPU cache.  In the
        # direct-reuse path, overlapping blocks use retained GPU data and save
        # CPU->GPU bandwidth.
        data_reused = hotspot_count if can_use_gpu_hotspots else 0
        
        stats = {
            'hotspot_count': hotspot_count,
            'cold_count': cold_count,
            'total_count': total_count,
            'hit_rate': hit_rate,
            'memory_mb': memory_mb,
            'num_gaussians': num_new_gaussians,
            'data_reused_count': data_reused,
            'foreground_read_ms': foreground_read_ms,
            'cpu_materialize_ms': max(
                0.0,
                (time.perf_counter() - load_start) * 1000.0 - foreground_read_ms,
            ),
            'h2d_events': (h2d_start_event, h2d_end_event),
        }
        
        return {
            'xyz': self.gpu_xyz,
            'scaling': self.gpu_scaling,
            'rotation': self.gpu_rotation,
            'opacity': self.gpu_opacity,
            'features_dc': self.gpu_features_dc,
            'features_rest': self.gpu_features_rest
        }, stats
    
    def get_retention_stats(self) -> Dict[str, float]:
        """Get cumulative resident-overlap retention statistics."""
        total_loaded = self.hotspot_stats['total_blocks_loaded']
        total_retained = self.hotspot_stats['total_blocks_retained']
        total_cold = self.hotspot_stats['total_blocks_cold']
        
        avg_hit_rate = total_retained / total_loaded if total_loaded > 0 else 0.0
        
        return {
            'total_iterations': self.hotspot_stats['total_iterations'],
            'avg_hit_rate': avg_hit_rate,
            'total_blocks_loaded': total_loaded,
            'total_blocks_retained': total_retained,
            'total_blocks_cold': total_cold,
            'bandwidth_savings_ratio': avg_hit_rate,  # Approx savings
        }
    
    def update_ram_cache(
        self,
        geometry_cache: Dict[str, torch.Tensor],
        sh_cache: torch.Tensor
    ):
        """
        Update RAM cache with modified GPU parameters (after optimizer step).
        
        This updates all parameter types:
        - Geometry: xyz, scaling, rotation, opacity
        - SH: features_dc, features_rest
        
        Args:
            geometry_cache: Dict with keys ['xyz', 'scaling', 'rotation', 'opacity']
                           Each value is a CPU tensor (N, dim) - will be updated in-place
            sh_cache: Full SH parameter cache in RAM (N, 48) - will be updated in-place
        """
        if self.gpu_xyz is None:
            print("[GPUWorkingSet] Warning: No parameters to update (empty working set)")
            return
        
        # Get global indices for scatter operation
        global_ids = self.local_to_global_idx.cpu().numpy()
        
        # ====================================================================
        # Update geometry parameters: GPU → CPU RAM
        # ====================================================================
        geometry_cache['xyz'][global_ids] = self.gpu_xyz.detach().cpu()
        geometry_cache['scaling'][global_ids] = self.gpu_scaling.detach().cpu()
        geometry_cache['rotation'][global_ids] = self.gpu_rotation.detach().cpu()
        geometry_cache['opacity'][global_ids] = self.gpu_opacity.detach().cpu()
        
        # ====================================================================
        # Update SH parameters: GPU → CPU RAM
        # ====================================================================
        # Concatenate DC and Rest
        gpu_sh_params = torch.cat([self.gpu_features_dc, self.gpu_features_rest], dim=1)  # (M, 48)
        cpu_sh_params = gpu_sh_params.detach().cpu()
        sh_cache[global_ids] = cpu_sh_params
        
        self._log(f"[GPUWorkingSet] Updated RAM cache for {len(global_ids):,} Gaussians")
        self._log("[GPUWorkingSet] Updated all parameters: geometry(11 dims) + SH(48 dims)")
    
    def get_working_set_size(self) -> Dict[str, float]:
        """Get current GPU memory usage statistics."""
        stats = {
            "num_gaussians": 0,
            "memory_mb": 0.0,
            "num_blocks": len(self.loaded_blocks)
        }
        
        if self.gpu_xyz is not None:
            num_gaussians = self.gpu_xyz.shape[0]
            # xyz(3) + scaling(3) + rotation(4) + opacity(1) + DC(3) + Rest(45) = 59 floats
            memory_mb = num_gaussians * 59 * 4 / (1024**2)
            
            stats["num_gaussians"] = num_gaussians
            stats["memory_mb"] = memory_mb
        
        return stats

    def reserve_writeback_staging(self, *, global_cap, world_size, owned_blocks):
        """Warm both slots before the first batch, without consuming a lease."""
        if world_size < 1 or owned_blocks < 0:
            raise ValueError("invalid world size or ownership count")
        # Half the average rank capacity per slot, bounded to 2 GiB.
        # Uncapped runs keep growing on demand.
        blocks = (max(0, global_cap) + 2 * world_size - 1) // (2 * world_size)
        blocks = min(blocks, owned_blocks, (2 << 30) // (self.block_size * 59 * 4))
        if not blocks:
            return 0
        if not all(event.is_set() for event in self._writeback_slot_available):
            raise RuntimeError("cannot reserve writeback storage while a slot is leased")
        rows = min(self.num_total, blocks * self.block_size)
        for i in range(len(self._writeback_staging_slots)):
            self._ensure_writeback_slot(i, rows)
            self._ensure_writeback_indices(i, blocks)
        return blocks

    def _acquire_writeback_staging(
        self,
        required_rows: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, threading.Event]:
        slot_idx = self._next_writeback_slot
        self._next_writeback_slot = (
            slot_idx + 1
        ) % len(self._writeback_staging_slots)
        available = self._writeback_slot_available[slot_idx]
        with tide_range("tide.wait.gpu_writeback"):
            available.wait()
        available.clear()
        try:
            staging, gpu_staging = self._ensure_writeback_slot(slot_idx, required_rows)
        except BaseException:
            available.set()
            raise
        return staging, gpu_staging, available

    def _ensure_writeback_slot(self, slot_idx, required_rows):
        staging = self._writeback_staging_slots[slot_idx]
        gpu_staging = self._writeback_gpu_staging_slots[slot_idx]
        if (
            staging is not None
            and gpu_staging is not None
            and required_rows <= self._writeback_staging_capacities[slot_idx]
        ):
            return staging, gpu_staging

        staging = _host_empty((required_rows, 59), torch.float32)
        gpu_staging = torch.empty(
            (required_rows, 59), dtype=torch.float32, device=self.device
        )
        self._writeback_staging_slots[slot_idx] = staging
        self._writeback_gpu_staging_slots[slot_idx] = gpu_staging
        self._writeback_staging_capacities[slot_idx] = required_rows
        self.writeback_stats['pinned_staging_bytes'] = sum(
            slot.numel() * slot.element_size()
            for slot in self._writeback_staging_slots if slot is not None
        )
        self.writeback_stats['pinned_staging'] = all(
            slot.is_pinned()
            for slot in self._writeback_staging_slots if slot is not None
        )
        return staging, gpu_staging

    def _ensure_writeback_indices(self, slot_idx, count):
        resource = self._writeback_resources[slot_idx]
        if resource.aux_cpu is None or resource.aux_cpu.shape[1] < count:
            capacity = max(count, 1 if resource.aux_cpu is None else resource.aux_cpu.shape[1] * 2)
            cpu = _host_empty((3, capacity), torch.long)
            gpu = torch.empty((3, capacity), dtype=torch.long, device=self.device)
            resource.aux_cpu, resource.aux_gpu = cpu, gpu
            resource.is_pinned = cpu.is_pinned()
        return resource

    def stage_updated_blocks(
        self,
        updated_block_ids: List[int],
        block_versions: Optional[Dict[int, int]] = None,
        origin_iteration: Optional[int] = None,
        block_origin_iterations: Optional[Dict[int, int]] = None,
    ) -> Optional[PendingBlockWriteback]:
        """Pack updated blocks and enqueue one batched D2H copy."""
        sources = {
            'xyz': self.gpu_xyz,
            'scaling': self.gpu_scaling,
            'rotation': self.gpu_rotation,
            'opacity': self.gpu_opacity,
            'features_dc': self.gpu_features_dc,
            'features_rest': self.gpu_features_rest,
        }
        if not updated_block_ids or any(tensor is None for tensor in sources.values()):
            return None

        plans = []
        local_slices = []
        for block_id in sorted(set(int(block_id) for block_id in updated_block_ids)):
            local_slice = self.block_to_gpu_slice.get(block_id)
            if local_slice is None:
                continue
            global_start = block_id * self.block_size
            expected_rows = min(self.block_size, self.num_total - global_start)
            local_rows = int(local_slice.stop - local_slice.start)
            row_count = min(expected_rows, local_rows)
            if row_count <= 0:
                continue
            plans.append((block_id, row_count))
            local_slices.append(slice(local_slice.start, local_slice.start + row_count))
        if not plans:
            return None

        total_rows = sum(row_count for _, row_count in plans)
        staging, gpu_staging, release_event = self._acquire_writeback_staging(total_rows)
        pinned = bool(self.writeback_stats['pinned_staging'])
        packed_cpu = staging[:total_rows]
        packed_gpu = gpu_staging[:total_rows]
        slot_idx = (self._next_writeback_slot - 1) % 2
        count = len(plans)
        try:
            resource = self._ensure_writeback_indices(slot_idx, count)
        except BaseException:
            release_event.set()
            raise
        self._writeback_generations[slot_idx] += 1
        generation = self._writeback_generations[slot_idx]
        # Use a compact prefix so one H2D copy carries all three vectors.
        host_indices = resource.aux_cpu.view(-1)[:3 * count].view(3, count)
        gpu_indices = resource.aux_gpu.view(-1)[:3 * count].view(3, count)
        offset = 0
        indices = host_indices.numpy()
        for position, (local_slice, (_, row_count)) in enumerate(zip(local_slices, plans)):
            indices[:, position] = (local_slice.start, row_count, offset)
            offset += row_count
        source_starts, row_counts, output_starts = gpu_indices.unbind(0)
        start_event, ready_event = resource.start_event, resource.end_event
        current_stream = torch.cuda.current_stream(self.device)
        with torch.cuda.stream(self._writeback_stream):
            self._writeback_stream.wait_stream(current_stream)
            start_event.record(self._writeback_stream)
            gpu_indices.copy_(host_indices, non_blocking=resource.is_pinned)
            if triton is not None:
                grid = (len(plans), triton.cdiv(self.block_size * 59, 256))
                _pack_resident_rows_kernel[grid](
                    sources['xyz'],
                    sources['scaling'],
                    sources['rotation'],
                    sources['opacity'],
                    sources['features_dc'],
                    sources['features_rest'],
                    source_starts,
                    row_counts,
                    output_starts,
                    packed_gpu,
                    COPY_BLOCK_SIZE=256,
                    num_warps=4,
                )
            else:  # pragma: no cover
                offset = 0
                for local_slice, (_, row_count) in zip(local_slices, plans):
                    packed_gpu[offset:offset + row_count] = torch.cat(
                        [source[local_slice] for source in sources.values()], dim=1
                    )
                    offset += row_count
            packed_cpu.copy_(packed_gpu, non_blocking=pinned)
            ready_event.record(self._writeback_stream)

        self.writeback_stats['batched_writebacks'] += 1
        self.writeback_stats['batched_writeback_blocks'] += len(plans)
        self.writeback_stats['batched_writeback_rows'] += total_rows
        self.writeback_stats['async_d2h_calls'] += 1
        return PendingBlockWriteback(
            plans,
            packed_cpu,
            start_event,
            ready_event,
            block_versions={
                block_id: int(block_versions[block_id])
                for block_id, _ in plans
                if block_versions is not None and block_id in block_versions
            },
            origin_iteration=origin_iteration,
            block_origin_iterations={
                block_id: int(block_origin_iterations[block_id])
                for block_id, _ in plans
                if (
                    block_origin_iterations is not None
                    and block_id in block_origin_iterations
                )
            },
            release_event=release_event,
            generation=generation,
            gpu_refs=[
                packed_gpu,
                source_starts,
                row_counts,
                output_starts,
                *sources.values(),
            ],
        )

    def stage_block_bounds(
        self,
        block_ids: List[int],
    ) -> Optional[PendingBlockBounds]:
        if self.gpu_xyz is None or not block_ids:
            return None

        plans = []
        for block_id in sorted(set(int(block_id) for block_id in block_ids)):
            local_slice = self.block_to_gpu_slice.get(block_id)
            if local_slice is None:
                continue
            global_start = block_id * self.block_size
            expected_rows = min(self.block_size, self.num_total - global_start)
            row_count = min(
                expected_rows,
                int(local_slice.stop - local_slice.start),
            )
            if row_count > 0:
                plans.append((block_id, int(local_slice.start), row_count))
        if not plans:
            return None

        block_ids_out = [block_id for block_id, _, _ in plans]
        starts = torch.tensor(
            [start for _, start, _ in plans],
            dtype=torch.long,
            device=self.device,
        )
        lengths = torch.tensor(
            [row_count for _, _, row_count in plans],
            dtype=torch.long,
            device=self.device,
        )
        bounds_gpu = torch.empty(
            (len(plans), 6), dtype=torch.float32, device=self.device
        )
        try:
            bounds_cpu = torch.empty(
                (len(plans), 6), dtype=torch.float32, pin_memory=True
            )
        except RuntimeError:
            bounds_cpu = torch.empty((len(plans), 6), dtype=torch.float32)

        ready_event = torch.cuda.Event()
        current_stream = torch.cuda.current_stream(self.device)
        with torch.cuda.stream(self._writeback_stream):
            self._writeback_stream.wait_stream(current_stream)
            if triton is not None:
                _resident_block_bounds_kernel[(len(plans),)](
                    self.gpu_xyz,
                    starts,
                    lengths,
                    bounds_gpu,
                    BLOCK_ROWS=self.block_size,
                    num_warps=8,
                )
            else:  # pragma: no cover
                for position, (_, start, row_count) in enumerate(plans):
                    xyz = self.gpu_xyz[start:start + row_count]
                    bounds_gpu[position, :3] = xyz.amin(dim=0)
                    bounds_gpu[position, 3:] = xyz.amax(dim=0)
            bounds_cpu.copy_(bounds_gpu, non_blocking=bounds_cpu.is_pinned())
            ready_event.record(self._writeback_stream)

        self.writeback_stats['bounds_updates'] += len(plans)
        return PendingBlockBounds(
            block_ids_out,
            bounds_cpu,
            ready_event,
            gpu_bounds=bounds_gpu,
        )
    
    def clear(self, release_cuda_cache: bool = True):
        """Clear GPU working set and release ALL memory.
        
        Note: During training iterations, prefer prepare_for_retention() which
        preserves GPU data for inter-batch resident-overlap reuse and avoids expensive
        torch.cuda.empty_cache() CUDA synchronization.
        """
        self.bump_layout_version()
        self._clear_storage(release_cuda_cache)

    def _clear_storage(self, release_cuda_cache: bool = True):
        self.gpu_xyz = None
        self.gpu_scaling = None
        self.gpu_rotation = None
        self.gpu_opacity = None
        self.gpu_features_dc = None
        self.gpu_features_rest = None
        self.block_to_gpu_slice.clear()
        self.loaded_blocks.clear()
        self.local_to_global_idx = None
        self._block_starts = None
        self._persistent_slot_capacity = 0
        self._persistent_block_to_slot.clear()
        self._persistent_free_slots.clear()
        
        # Force garbage collection
        if release_cuda_cache and torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    def prepare_for_retention(self):
        """Preserve GPU working set for next iteration's resident-overlap reuse.
        
        Unlike clear(), this keeps GPU tensors and block mappings alive so that
        the next call to load_visible_blocks_with_retention() can:
        - Reuse overlapping block data directly from GPU when that path is valid,
          saving CPU->GPU bandwidth for overlapping blocks
        - Skip torch.cuda.empty_cache() CUDA sync overhead
          and log accurate retention statistics for monitoring spatial locality
        
        Detaches from autograd graph to allow computation graph garbage collection.
        Does NOT call torch.cuda.empty_cache() to avoid CUDA synchronization overhead.
        
        The retained GPU memory (~2-4 GB working set) is automatically freed when
        the next iteration's load_visible_blocks_with_retention() reassigns tensors.
        
        Interface compatible: all public methods (load_visible_blocks_with_retention,
        get_retention_stats, get_working_set_size, clear) continue to work correctly.
        """
        if self.gpu_xyz is not None:
            # Detach from autograd to release computation graph (grads, optimizer states)
            # while keeping the data tensor alive for resident-overlap reuse.
            self.gpu_xyz = self.gpu_xyz.detach()
            self.gpu_scaling = self.gpu_scaling.detach()
            self.gpu_rotation = self.gpu_rotation.detach()
            self.gpu_opacity = self.gpu_opacity.detach()
            self.gpu_features_dc = self.gpu_features_dc.detach()
            self.gpu_features_rest = self.gpu_features_rest.detach()
        # Keep block_to_gpu_slice, loaded_blocks, local_to_global_idx intact
        # previous_blocks is already set by load_visible_blocks_with_retention()
    
    def __del__(self):
        """Cleanup on deletion."""
        self.clear()
        self._writeback_staging = None
