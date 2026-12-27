"""Per-rank and global batch metrics for distributed TideGS."""

from __future__ import annotations

import csv
from contextlib import ExitStack
from itertools import zip_longest
import json
import math
import os
import socket
import threading
import time
from pathlib import Path
from typing import Dict, Iterable, List
from utils.pipeline_mode import normalize_pipeline_mode
from utils.tide_trace import tide_range

from .gradient_schema import (
    GRADIENT_COMPONENTS,
    GRAD_NEAR_ZERO_THRESHOLDS,
    gradient_stat_fields,
)


STATE_PREFETCH_TIME_FIELDS = (
    "state_fetch_ms", "state_parsepack_ms", "state_h2d_ms",
    "state_decode_kernel_ms", "state_restore_wait_ms", "state_prefetch_drain_wait_ms",
)
STATE_PREFETCH_COUNT_FIELDS = (
    "state_prefetch_hits", "state_prefetch_misses", "state_prefetch_stale",
    "state_prefetch_dropped", "state_prefetch_bytes_live", "state_prefetch_bytes_peak",
    "state_prefetch_requested", "state_prefetch_ready", "state_prefetch_consumed",
    "state_prefetch_drain_count",
)
STATE_PREFETCH_FIELDS = STATE_PREFETCH_TIME_FIELDS + STATE_PREFETCH_COUNT_FIELDS


BATCH_FIELDS = [
    'iteration',
    'optimizer_step',
    'rank',
    'pipeline_mode',
    'optimizer_algorithm',
    'local_cameras',
    'requested_microbatch',
    'effective_microbatch',
    'pair_upper_bound',
    'pair_overflow_fallback',
    'cuda_graph_mode',
    'cuda_graph_fixed_shape_supported',
    'cuda_graph_capture_count',
    'cuda_graph_replay_count',
    'cuda_graph_eager_count',
    'cuda_graph_capture_failures',
    'tile_count',
    'tile_pairs_total',
    'tile_pairs_max',
    'tile_pairs_p50',
    'tile_pairs_p95',
    'tile_pairs_p99',
    'tile_load_imbalance',
    'step_start_unix_ns',
    'step_end_unix_ns',
    'step_start_mono_ns',
    'step_end_mono_ns',
    'step_total_wall_ms',
    'cycle_ms',
    'metrics_emit_ms',
    'metrics_overhead_ratio',
    'wall_schedule_ms',
    'wall_cam_prefetch_wait_ms',
    'wall_plan_dispatch_ms',
    'wall_cam_h2d_ms',
    'wall_param_evict_submit_ms',
    'wall_param_load_ms',
    'wall_state_restore_drain_ms',
    'wall_state_evict_lease_wait_ms',
    'wall_state_evict_snapshot_ms',
    'wall_state_admit_ms',
    'wall_micro_exec_ms',
    'wall_opt_step_ms',
    'wall_bounds_retention_ms',
    'wall_rank_sync_ms',
    'wall_mem_monitor_ms',
    'wall_loss_logging_ms',
    'wall_plan_finalize_wait_ms',
    'wall_post_cleanup_ms',
    'wall_untracked_ms',
    'sub_cam_matrix_ms',
    'sub_cam_image_upload_ms',
    'sub_state_encode_wait_ms',
    'sub_param_ssd_urgent_ms',
    'sub_param_inflight_wait_ms',
    'sub_param_cpu_pack_ms',
    'sub_state_encode_backpressure_ms',
    'sub_state_restore_wait_ms',
    'gpu_union_train_ms',
    'gpu_union_forward_ms',
    'gpu_union_backward_ms',
    'gpu_stage_param_h2d_ms',
    'gpu_stage_proj_cull_ms',
    'gpu_stage_c1_metadata_ms',
    'gpu_stage_c1_payload_ms',
    'gpu_stage_c1_wait_ms',
    'gpu_stage_render_ms',
    'gpu_stage_loss_ms',
    'gpu_stage_grad_interm_ms',
    'gpu_stage_c2_ms',
    'gpu_stage_c2_wait_ms',
    'gpu_stage_grad_final_ms',
    'gpu_stage_opt_ms',
    'bg_plan_resolution',
    'bg_plan_ready_in_compute',
    'bg_plan_cull_backend',
    'bg_plan_cull_wall_ms',
    'bg_plan_cull_gpu_kernel_ms',
    'bg_plan_cull_gpu_d2h_ms',
    'bg_plan_preview_ms',
    'bg_plan_cpu_select_ms',
    'bg_plan_request_pack_ms',
    'bg_plan_result_transfer_ms',
    'bg_plan_result_pack_ms',
    'sub_plan_join_ms',
    'bg_plan_publish_ms',
    'bg_plan_repair_ms',
    'bg_plan_exact_ms',
    'bg_state_target_iter',
    'bg_state_fetch_ms',
    'bg_state_parsepack_ms',
    'bg_state_h2d_ms',
    'bg_state_decode_ms',
    'bg_state_drain_wait_ms',
    'bg_state_hits',
    'bg_state_misses',
    'bg_state_stale',
    'bg_state_dropped',
    'sync_compute_ready_mono_ns',
    'sync_step_done_mono_ns',
    'xfer_param_evict_d2h_bytes',
    'xfer_param_admit_h2d_bytes',
    'xfer_param_ssd_urgent_bytes',
    'xfer_state_evict_raw_bytes',
    'xfer_state_evict_quant_bytes',
    'xfer_state_admit_h2d_bytes',
    'cap_uncapped_active_set',
    'cap_global_blocks',
    'cap_per_rank_blocks',
    'cap_gpu_slot_blocks',
    'cap_gpu_slot_growth_blocks',
    'cap_opt_slot_blocks',
    'blk_global_active',
    'blk_global_resident',
    'blk_global_active_resident',
    'blk_rank_active',
    'blk_rank_grad_active',
    'blk_rank_resident',
    'blk_rank_active_missing',
    'blk_rank_inactive_resident',
    'blk_cold_admitted',
    'blk_retained',
    'blk_updated',
    'blk_param_ram_hit',
    'blk_param_ssd_urgent',
    'blk_param_inflight_wait',
    'blk_pred_stream_in',
    'blk_pred_missing',
    'blk_pred_extra',
    'blk_pred_replanned',
    'blk_cull_cache_hit_cams',
    'blk_cull_gpu_cams',
    'blk_cull_output',
    'gs_owner_active',
    'gs_collective_participating',
    'gs_zero_opacity_sentinel',
    'gs_touched',
    'gs_opt_touched_rows',
    'gs_opt_cold_rows',
    'gs_clipped_values',
    'mem_cuda_alloc_bytes',
    'mem_cuda_reserved_bytes',
    'mem_cuda_peak_alloc_bytes',
    'mem_cuda_peak_reserved_bytes',
    'err_state_encode_count',
    'err_owner_violation_count',
]

LEGACY_TO_BATCH = {
    'ssd_urgent_read_ms': 'sub_param_ssd_urgent_ms',
    'prefetch_inflight_wait_ms': 'sub_param_inflight_wait_ms',
    'cpu_materialize_ms': 'sub_param_cpu_pack_ms',
    'encode_backpressure_ms': 'sub_state_encode_backpressure_ms',
    'state_restore_wait_ms': 'sub_state_restore_wait_ms',
    'train_ms': 'gpu_union_train_ms',
    'gsplat_forward_ms': 'gpu_union_forward_ms',
    'backward_ms': 'gpu_union_backward_ms',
    'resident_load_h2d_ms': 'gpu_stage_param_h2d_ms',
    'gaussian_projection_cull_ms': 'gpu_stage_proj_cull_ms',
    'c1_metadata_ms': 'gpu_stage_c1_metadata_ms',
    'c1_payload_ms': 'gpu_stage_c1_payload_ms',
    'c1_wait_ms': 'gpu_stage_c1_wait_ms',
    'pipeline_render_ms': 'gpu_stage_render_ms',
    'loss_ms': 'gpu_stage_loss_ms',
    'intermediate_grad_ms': 'gpu_stage_grad_interm_ms',
    'c2_ms': 'gpu_stage_c2_ms',
    'final_grad_ms': 'gpu_stage_grad_final_ms',
    'optimizer_ms': 'gpu_stage_opt_ms',
    'plan_resolution': 'bg_plan_resolution',
    'plan_ready_during_compute': 'bg_plan_ready_in_compute',
    'block_cull_backend': 'bg_plan_cull_backend',
    'block_cull_ms': 'bg_plan_cull_wall_ms',
    'block_cull_gpu_kernel_ms': 'bg_plan_cull_gpu_kernel_ms',
    'block_cull_gpu_d2h_ms': 'bg_plan_cull_gpu_d2h_ms',
    'plan_preview_snapshot_ms': 'bg_plan_preview_ms',
    'plan_cpu_background_ms': 'bg_plan_cpu_select_ms',
    'plan_publish_ms': 'bg_plan_publish_ms',
    'prediction_repair_ms': 'bg_plan_repair_ms',
    'prediction_exact_plan_ms': 'bg_plan_exact_ms',
    'state_prefetch_target_iteration': 'bg_state_target_iter',
    'state_fetch_ms': 'bg_state_fetch_ms',
    'state_parsepack_ms': 'bg_state_parsepack_ms',
    'state_h2d_ms': 'bg_state_h2d_ms',
    'state_decode_kernel_ms': 'bg_state_decode_ms',
    'state_prefetch_drain_wait_ms': 'bg_state_drain_wait_ms',
    'state_prefetch_hits': 'bg_state_hits',
    'state_prefetch_misses': 'bg_state_misses',
    'state_prefetch_stale': 'bg_state_stale',
    'state_prefetch_dropped': 'bg_state_dropped',
    'h2d_bytes': 'xfer_param_admit_h2d_bytes',
    'ssd_urgent_read_bytes': 'xfer_param_ssd_urgent_bytes',
    'uncapped_active_set': 'cap_uncapped_active_set',
    'resident_global_capacity_blocks': 'cap_global_blocks',
    'resident_per_rank_capacity_blocks': 'cap_per_rank_blocks',
    'gpu_slot_capacity_blocks': 'cap_gpu_slot_blocks',
    'gpu_slot_growth_blocks': 'cap_gpu_slot_growth_blocks',
    'optimizer_slot_capacity_blocks': 'cap_opt_slot_blocks',
    'global_active_blocks': 'blk_global_active',
    'global_resident_blocks': 'blk_global_resident',
    'global_active_resident_blocks': 'blk_global_active_resident',
    'rank_active_blocks': 'blk_rank_active',
    'rank_gradient_active_blocks': 'blk_rank_grad_active',
    'rank_resident_blocks': 'blk_rank_resident',
    'rank_active_missing_blocks': 'blk_rank_active_missing',
    'rank_inactive_resident_blocks': 'blk_rank_inactive_resident',
    'cold_blocks': 'blk_cold_admitted',
    'retained_blocks': 'blk_retained',
    'updated_blocks': 'blk_updated',
    'ram_hit_blocks': 'blk_param_ram_hit',
    'ssd_urgent_read_blocks': 'blk_param_ssd_urgent',
    'inflight_wait_blocks': 'blk_param_inflight_wait',
    'predicted_stream_in_blocks': 'blk_pred_stream_in',
    'prediction_missing_blocks': 'blk_pred_missing',
    'prediction_extra_blocks': 'blk_pred_extra',
    'prediction_replanned': 'blk_pred_replanned',
    'block_cull_cache_hit_cameras': 'blk_cull_cache_hit_cams',
    'block_cull_gpu_cameras': 'blk_cull_gpu_cams',
    'block_cull_output_blocks': 'blk_cull_output',
    'owner_active_gaussians': 'gs_owner_active',
    'collective_participation_gaussians': 'gs_collective_participating',
    'uses_zero_opacity_sentinel': 'gs_zero_opacity_sentinel',
    'touched_gaussians': 'gs_touched',
    'optimizer_touched_rows': 'gs_opt_touched_rows',
    'optimizer_cold_rows': 'gs_opt_cold_rows',
    'clipped_values': 'gs_clipped_values',
    'cuda_allocated_bytes': 'mem_cuda_alloc_bytes',
    'cuda_reserved_bytes': 'mem_cuda_reserved_bytes',
    'cuda_peak_allocated_bytes': 'mem_cuda_peak_alloc_bytes',
    'cuda_peak_reserved_bytes': 'mem_cuda_peak_reserved_bytes',
    'encode_errors': 'err_state_encode_count',
    'owner_violations': 'err_owner_violation_count',
}

def canonical_batch_row(row):
    result = {field: row.get(field) for field in BATCH_FIELDS}
    for old, new in LEGACY_TO_BATCH.items():
        if new not in row and old in row:
            result[new] = row[old]
    return result


def cuda_event_offset_ms(anchor, event, offsets):
    """Offsets live only while the batch and its event references are alive."""
    key = id(event)
    if key not in offsets:
        offsets[key] = float(anchor.elapsed_time(event))
    return offsets[key]


def cuda_interval_union_ms(anchor_event, intervals, *, offsets=None) -> float:
    """Measure covered time, not summed latency, across CUDA streams.

    All events must have completed on the same device. Negative offsets are
    valid for stages preceding the batch anchor.
    """
    if offsets is None:
        offsets = {}
    spans = sorted(
        (cuda_event_offset_ms(anchor_event, start, offsets),
         cuda_event_offset_ms(anchor_event, end, offsets))
        for start, end in intervals
    )
    total = 0.0
    right = float("-inf")
    for start, end in spans:
        if end < start:
            raise ValueError("CUDA interval ends before it starts")
        total += max(0.0, end - max(start, right))
        right = max(right, end)
    return total


GRAD_ZERO_COMPONENTS = GRADIENT_COMPONENTS
GRAD_ZERO_HISTOGRAM_FIELDS = [
    f"projection_cull_zero_gradient_elements_{count}_gaussians"
    for count in range(60)
]
GRAD_NEAR_ZERO_HISTOGRAM_FIELDS = [
    f"projection_cull_near_zero_elements_{count}_gaussians"
    for count in range(60)
]
GRAD_ZERO_VALUE_FIELDS = [
    "projection_cull_unique_gaussians",
    "projection_cull_parameter_elements",
    "projection_cull_zero_gradient_elements",
    "projection_cull_nonfinite_gradient_elements",
    "projection_cull_all_zero_gradient_gaussians",
    "raw_sampled_gaussians",
] + [
    f"projection_cull_{component}_{suffix}"
    for component in GRAD_ZERO_COMPONENTS
    for suffix in (
        "parameter_elements",
        "zero_gradient_elements",
        "nonfinite_gradient_elements",
    )
] + [
    f"projection_cull_abs_le_{token}_gradient_elements"
    for token, _ in GRAD_NEAR_ZERO_THRESHOLDS
] + [
    f"projection_cull_{component}_abs_le_{token}_gradient_elements"
    for component in GRAD_ZERO_COMPONENTS
    for token, _ in GRAD_NEAR_ZERO_THRESHOLDS
] + GRAD_ZERO_HISTOGRAM_FIELDS + GRAD_NEAR_ZERO_HISTOGRAM_FIELDS
GRAD_ACTIVE_VALUE_FIELDS = gradient_stat_fields(
    "projection_cull",
    include_sample_count=True,
    include_active=True,
)[len(GRAD_ZERO_VALUE_FIELDS):]
TILE_KEEP_GRAD_VALUE_FIELDS = gradient_stat_fields(
    "tile_mask_keep",
    include_sample_count=False,
    include_active=True,
)
TILE_MASK_COUNT_FIELDS = [
    "projection_cull_nonzero_gradient_gaussians",
    "tile_mask_keep_nonzero_gradient_gaussians",
    "tile_mask_rejected_gaussians",
    "tile_mask_rejected_all_zero_gradient_gaussians",
    "tile_mask_rejected_nonzero_gradient_gaussians",
    "would_drop_nonzero_gradient_gaussians",
    "tile_mask_projection_pairs",
    "tile_mask_kept_projection_pairs",
    "tile_mask_candidate_tile_pairs_before",
    "tile_mask_candidate_tile_pairs_after",
    "tile_mask_contributing_tile_pairs",
]
GRAD_METRIC_VALUE_FIELDS = (
    GRAD_ZERO_VALUE_FIELDS
    + GRAD_ACTIVE_VALUE_FIELDS
    + TILE_KEEP_GRAD_VALUE_FIELDS
    + TILE_MASK_COUNT_FIELDS
)
GRAD_ZERO_ONCE_FIELDS = [
    "optimizer_step",
    "active_sh_degree",
    "active_parameter_width",
    "near_zero_threshold",
    "tile_contribution_mode",
    "tile_alpha_threshold",
    "tile_drop_gradients_observed",
]
GRAD_ZERO_FIELDS = (
    ["iteration", "rank"] + GRAD_ZERO_ONCE_FIELDS + GRAD_METRIC_VALUE_FIELDS
)
GRAD_ZERO_GLOBAL_FIELDS = (
    ["iteration", "world_size"] + GRAD_ZERO_ONCE_FIELDS + GRAD_METRIC_VALUE_FIELDS
)

PARTIAL_GRAD_FIELDS = [
    "iteration",
    "optimizer_step",
    "rank",
    "world_size",
    "partial_records_total",
    "partial_records_all_zero",
    "partial_records_nonzero",
    "partial_exact_zero_ratio",
]
PARTIAL_GRAD_GLOBAL_FIELDS = [
    "iteration",
    "optimizer_step",
    "world_size",
    "partial_records_total",
    "partial_records_all_zero",
    "partial_records_nonzero",
    "partial_exact_zero_ratio",
]

IO_FIELDS = [
    "operation",
    "tier",
    "rank",
    "origin_iteration",
    "target_iteration",
    "blocks",
    "bytes",
    "service_ms",
]

SUM_FIELDS = {
    'cuda_graph_capture_count',
    'cuda_graph_replay_count',
    'cuda_graph_eager_count',
    'cuda_graph_capture_failures',
    'tile_count',
    'tile_pairs_total',
    'bg_state_dropped',
    'bg_state_hits',
    'bg_state_misses',
    'bg_state_stale',
    'blk_cold_admitted',
    'blk_cull_cache_hit_cams',
    'blk_cull_gpu_cams',
    'blk_cull_output',
    'blk_param_inflight_wait',
    'blk_param_ram_hit',
    'blk_param_ssd_urgent',
    'blk_rank_active',
    'blk_rank_active_missing',
    'blk_rank_grad_active',
    'blk_rank_inactive_resident',
    'blk_rank_resident',
    'blk_retained',
    'blk_updated',
    'cap_gpu_slot_blocks',
    'cap_gpu_slot_growth_blocks',
    'cap_opt_slot_blocks',
    'err_owner_violation_count',
    'err_state_encode_count',
    'gs_clipped_values',
    'gs_collective_participating',
    'gs_opt_cold_rows',
    'gs_opt_touched_rows',
    'gs_owner_active',
    'gs_touched',
    'gs_zero_opacity_sentinel',
    'local_cameras',
    'mem_cuda_alloc_bytes',
    'mem_cuda_peak_alloc_bytes',
    'mem_cuda_peak_reserved_bytes',
    'mem_cuda_reserved_bytes',
    'xfer_param_admit_h2d_bytes',
    'xfer_param_evict_d2h_bytes',
    'xfer_param_ssd_urgent_bytes',
    'xfer_state_admit_h2d_bytes',
    'xfer_state_evict_quant_bytes',
    'xfer_state_evict_raw_bytes',
}
GLOBAL_ONCE_FIELDS = {
    'requested_microbatch',
    'effective_microbatch',
    'pair_upper_bound',
    'pair_overflow_fallback',
    'cuda_graph_fixed_shape_supported',
    'tile_pairs_max',
    'tile_pairs_p50',
    'tile_pairs_p95',
    'tile_pairs_p99',
    'tile_load_imbalance',
    'bg_plan_ready_in_compute',
    'bg_state_target_iter',
    'blk_global_active',
    'blk_global_active_resident',
    'blk_global_resident',
    'blk_pred_extra',
    'blk_pred_missing',
    'blk_pred_replanned',
    'blk_pred_stream_in',
    'cap_global_blocks',
    'cap_per_rank_blocks',
    'cap_uncapped_active_set',
    'optimizer_step',
}
GLOBAL_TEXT_ONCE_FIELDS = {
    'cuda_graph_mode',
    'bg_plan_cull_backend',
    'bg_plan_resolution',
    'optimizer_algorithm',
    'pipeline_mode',
}
TIME_FIELDS = [field for field in BATCH_FIELDS if field.endswith('_ms')]
SYNC_GLOBAL_FIELDS = ['sync_ready_last_rank', 'sync_ready_spread_ms',
                      'sync_done_last_rank', 'sync_done_spread_ms', 'end_last_rank']
GLOBAL_FIELDS = (["iteration", "world_size"]
    + sorted(SUM_FIELDS | GLOBAL_ONCE_FIELDS | GLOBAL_TEXT_ONCE_FIELDS)
    + [f"{field}_max" for field in TIME_FIELDS]
    + [f"{field}_mean" for field in TIME_FIELDS] + SYNC_GLOBAL_FIELDS)

ASYNC_OPERATION_FIELDS = {
    "ssd_read_urgent": (
        "target_iteration",
        "ssd_urgent_read_blocks",
        "ssd_urgent_read_bytes",
        "ssd_urgent_read_service_ms",
    ),
    "ssd_read_future": (
        "target_iteration",
        "ssd_future_read_blocks",
        "ssd_future_read_bytes",
        "prefetch_ssd_ms",
    ),
    "cpu_materialize_future": (
        "target_iteration",
        "prefetch_cpu_blocks",
        "prefetch_cpu_bytes",
        "prefetch_cpu_ms",
    ),
    "gpu_d2h": (
        "origin_iteration",
        "gpu_d2h_blocks",
        "gpu_d2h_bytes",
        "gpu_d2h_ms",
    ),
    "cpu_cache_commit": (
        "origin_iteration",
        "cpu_cache_commit_blocks",
        "cpu_cache_commit_bytes",
        "cpu_cache_commit_ms",
    ),
    "ssd_write_async": (
        "origin_iteration",
        "ssd_write_blocks",
        "ssd_write_bytes",
        "ssd_write_service_ms",
    ),
    "ssd_write_sync": (
        "origin_iteration",
        "ssd_write_blocks",
        "ssd_write_bytes",
        "ssd_write_service_ms",
    ),
}
ASYNC_SUM_FIELDS = {
    values[index]
    for values in ASYNC_OPERATION_FIELDS.values()
    for index in (1, 2)
}
ASYNC_TIME_FIELDS = {
    values[3] for values in ASYNC_OPERATION_FIELDS.values()
}
ASYNC_FIELDS = (
    ["iteration", "rank"]
    + sorted(ASYNC_SUM_FIELDS)
    + sorted(ASYNC_TIME_FIELDS)
)
ASYNC_GLOBAL_FIELDS = (
    ["iteration", "world_size"]
    + sorted(ASYNC_SUM_FIELDS)
    + [f"{field}_max" for field in sorted(ASYNC_TIME_FIELDS)]
    + [f"{field}_mean" for field in sorted(ASYNC_TIME_FIELDS)]
)
COMPACTION_FIELDS = [
    "trigger",
    "iteration",
    "rank",
    "rounds",
    "before_patches",
    "after_patches",
    "input_bytes",
    "output_bytes",
    "reclaimed_bytes",
    "duration_ms",
    "actual_concurrency",
]
COMPACTION_GLOBAL_FIELDS = [
    "trigger",
    "iteration",
    "world_size",
    "rounds",
    "before_patches",
    "after_patches",
    "input_bytes",
    "output_bytes",
    "reclaimed_bytes",
    "duration_ms_max",
    "duration_ms_mean",
    "actual_concurrency",
]


def _append_tsv_rows(
    path: Path, fields: Iterable[str], rows: Iterable[Dict[str, object]]
) -> None:
    rows = list(rows)
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(fields)
    needs_header = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fields,
            delimiter="\t",
            extrasaction="ignore",
        )
        if needs_header:
            writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, 0) for field in fields})


def _append_tsv(path: Path, fields: Iterable[str], row: Dict[str, object]) -> None:
    _append_tsv_rows(path, fields, [row])


def _write_tsv(
    path: Path,
    fields: Iterable[str],
    rows: Iterable[Dict[str, object]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(fields)
    temp_path = path.with_name(f"{path.name}.tmp")
    with open(temp_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fields,
            delimiter="\t",
            extrasaction="ignore",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, 0) for field in fields})
    temp_path.replace(path)


class DistributedMetricsWriter:
    def __init__(self, *, args, context):
        self.context = context
        self.detailed_timeline_enabled = bool(getattr(args, "tide_detailed_metrics", False))
        self.light_timeline_enabled = bool(getattr(args, "tide_light_timeline", False))
        self.summary_enabled = bool(getattr(args, "tide_summary_metrics", False))
        if sum((self.summary_enabled, self.light_timeline_enabled, self.detailed_timeline_enabled)) > 1:
            raise ValueError("Summary, light and detailed metrics are mutually exclusive")
        self.timeline_enabled = self.light_timeline_enabled or self.detailed_timeline_enabled
        self.enabled = self.timeline_enabled or self.summary_enabled
        self._streams = {}
        self._batch_count = 0
        self._emit_times = {}
        self._closed = False
        self.grad_zero_enabled = bool(
            getattr(args, "tide_grad_zero_metrics", False)
        )
        self.grad_zero_interval = max(
            1, int(getattr(args, "tide_grad_zero_metrics_interval", 1))
        )
        self.partial_grad_enabled = bool(
            getattr(args, "tide_partial_grad_metrics", False)
        )
        self.grad_near_zero_threshold = float(
            getattr(args, "tide_grad_near_zero_threshold", 1e-8)
        )
        if (
            not math.isfinite(self.grad_near_zero_threshold)
            or self.grad_near_zero_threshold < 0.0
        ):
            raise ValueError(
                "tide_grad_near_zero_threshold must be finite and non-negative"
            )
        self.grad_sample_rows = int(
            getattr(args, "tide_grad_sample_rows", 8192)
        )
        if self.grad_sample_rows < -1:
            raise ValueError("tide_grad_sample_rows must be -1, 0, or positive")
        self.grad_stats_chunk_rows = max(
            1, int(getattr(args, "tide_grad_stats_chunk_rows", 262144))
        )
        self.rank_path = Path(args.log_folder) / f"metrics_batch_rank{context.rank}.tsv"
        self.io_path = Path(args.log_folder) / f"metrics_io_rank{context.rank}.tsv"
        self.timeline_path = (
            Path(args.log_folder) / f"timeline_events_rank{context.rank}.jsonl"
        )
        self.global_path = Path(args.log_folder) / "metrics_batch_global.tsv"
        self.grad_zero_rank_path = (
            Path(args.log_folder) / f"metrics_grad_zero_rank{context.rank}.tsv"
        )
        self.grad_zero_global_path = (
            Path(args.log_folder) / "metrics_grad_zero_global.tsv"
        )
        self.partial_grad_rank_path = (
            Path(args.log_folder) / f"metrics_partial_grad_rank{context.rank}.tsv"
        )
        self.partial_grad_global_path = (
            Path(args.log_folder) / "metrics_partial_grad_global.tsv"
        )
        self.grad_sample_dir = Path(args.log_folder) / "grad_samples"
        self.async_rank_path = (
            Path(args.log_folder)
            / f"metrics_async_iteration_rank{context.rank}.tsv"
        )
        self.async_global_path = (
            Path(args.log_folder) / "metrics_async_iteration_global.tsv"
        )
        self.compaction_rank_path = (
            Path(args.log_folder)
            / f"metrics_compaction_rank{context.rank}.tsv"
        )
        self.compaction_global_path = (
            Path(args.log_folder) / "metrics_compaction_global.tsv"
        )
        self._async_by_iteration: Dict[int, Dict[str, float]] = {}
        self._async_finalized = False
        self._timeline_lock = threading.Lock()
        self._timeline_host = socket.gethostname()
        self._timeline_pid = os.getpid()

    def should_write_grad_zero(self, optimizer_step: int) -> bool:
        """Sample by batch/optimizer step, not raw iteration (which advances by bsz)."""

        return (
            self.grad_zero_enabled
            and int(optimizer_step) % self.grad_zero_interval == 0
        )

    def should_write_partial_grad(self, optimizer_step: int) -> bool:
        """Use the existing gradient-metric sampling interval."""

        return (
            self.partial_grad_enabled
            and int(optimizer_step) % self.grad_zero_interval == 0
        )

    def write_partial_grad(
        self,
        *,
        iteration: int,
        optimizer_step: int,
        partial_records_total: int,
        partial_records_all_zero: int,
    ) -> None:
        """Write receive-side record counts independently of owner gradients."""

        if not self.partial_grad_enabled:
            return
        total = int(partial_records_total)
        all_zero = int(partial_records_all_zero)
        if total < 0 or all_zero < 0 or all_zero > total:
            raise ValueError(
                "partial-gradient counters must satisfy "
                f"0 <= all_zero <= total; got {all_zero}, {total}"
            )
        rank_row = {
            "iteration": int(iteration),
            "optimizer_step": int(optimizer_step),
            "rank": int(self.context.rank),
            "world_size": int(self.context.world_size),
            "partial_records_total": total,
            "partial_records_all_zero": all_zero,
            "partial_records_nonzero": total - all_zero,
            "partial_exact_zero_ratio": (all_zero / total) if total else 0.0,
        }
        _append_tsv(self.partial_grad_rank_path, PARTIAL_GRAD_FIELDS, rank_row)
        rank_rows = self.context.all_gather_object(rank_row)
        if not self.context.is_rank0:
            return
        global_total = sum(int(row.get("partial_records_total", 0)) for row in rank_rows)
        global_zero = sum(
            int(row.get("partial_records_all_zero", 0)) for row in rank_rows
        )
        if global_zero > global_total:
            raise RuntimeError(
                "global partial-gradient counters violate all_zero <= total: "
                f"{global_zero} > {global_total}"
            )
        global_row = {
            "iteration": int(iteration),
            "optimizer_step": int(optimizer_step),
            "world_size": int(self.context.world_size),
            "partial_records_total": global_total,
            "partial_records_all_zero": global_zero,
            "partial_records_nonzero": global_total - global_zero,
            "partial_exact_zero_ratio": (
                global_zero / global_total if global_total else 0.0
            ),
        }
        _append_tsv(
            self.partial_grad_global_path,
            PARTIAL_GRAD_GLOBAL_FIELDS,
            global_row,
        )

    def write_grad_zero(self, row: Dict[str, object]) -> None:
        """Write exact/near-zero gradient counts for projection-cull survivors.

        Gaussian ownership is disjoint across ranks, so summing the per-rank
        unique-row counts and 0..59 histogram yields the global distribution.
        """

        if not self.grad_zero_enabled:
            return
        rank_row = dict(row)
        rank_row["rank"] = self.context.rank
        _append_tsv(self.grad_zero_rank_path, GRAD_ZERO_FIELDS, rank_row)
        with tide_range("tide.comm.metrics.gather"):
            rank_rows: List[Dict[str, object]] = self.context.all_gather_object(rank_row)
        if not self.context.is_rank0:
            return
        global_row: Dict[str, object] = {
            "iteration": int(rank_row["iteration"]),
            "world_size": int(self.context.world_size),
        }
        for field in GRAD_ZERO_ONCE_FIELDS:
            values = [value.get(field) for value in rank_rows]
            if any(value != values[0] for value in values[1:]):
                raise RuntimeError(
                    f"Distributed ranks disagree on grad metric {field}: {values}"
                )
            global_row[field] = values[0]
        for field in GRAD_METRIC_VALUE_FIELDS:
            global_row[field] = sum(
                int(value.get(field, 0)) for value in rank_rows
            )
        _append_tsv(
            self.grad_zero_global_path,
            GRAD_ZERO_GLOBAL_FIELDS,
            global_row,
        )

    def write_grad_sample(self, payload: Dict[str, object]) -> Path | None:
        """Persist a bounded, rank-local raw gradient sample for one batch."""

        if not self.grad_zero_enabled or self.grad_sample_rows == 0:
            return None
        import torch

        self.grad_sample_dir.mkdir(parents=True, exist_ok=True)
        optimizer_step = int(payload["optimizer_step"])
        iteration = int(payload["iteration"])
        path = self.grad_sample_dir / (
            f"grad_sample_step{optimizer_step:06d}_iter{iteration:09d}_"
            f"rank{self.context.rank}.pt"
        )
        temporary = path.with_suffix(".pt.tmp")
        torch.save({**payload, "rank": int(self.context.rank)}, temporary)
        os.replace(temporary, path)
        return path

    def _timeline_event(
        self,
        *,
        name: str,
        lane: str,
        start_ns: int,
        end_ns: int | None = None,
        iteration: int | None = None,
        target_iteration: int | None = None,
        timing_source: str = "host_monotonic",
        **fields,
    ) -> Dict[str, object]:
        start_ns = int(start_ns)
        end_ns = start_ns if end_ns is None else int(end_ns)
        if end_ns < start_ns:
            raise ValueError(
                f"Timeline event {name!r} ends before it starts: "
                f"{end_ns} < {start_ns}"
            )
        return {
            "clock": "perf_counter_ns",
            "host": self._timeline_host,
            "pid": self._timeline_pid,
            "rank": int(self.context.rank),
            "name": str(name),
            "lane": str(lane),
            "start_ns": start_ns,
            "end_ns": end_ns,
            "duration_ns": end_ns - start_ns,
            "iteration": None if iteration is None else int(iteration),
            "target_iteration": (
                None if target_iteration is None else int(target_iteration)
            ),
            "timing_source": str(timing_source),
            **fields,
        }

    def _append_timeline_events(self, events: Iterable[Dict[str, object]]) -> None:
        events = list(events)
        if not events:
            return
        with self._timeline_lock:
            self.timeline_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.timeline_path, "a", encoding="utf-8") as handle:
                for event in events:
                    handle.write(json.dumps(event, sort_keys=True) + "\n")

    def write_timeline_event(
        self,
        *,
        name: str,
        lane: str,
        start_ns: int,
        end_ns: int | None = None,
        iteration: int | None = None,
        target_iteration: int | None = None,
        timing_source: str = "host_monotonic",
        **fields,
    ) -> None:
        """Append one interval; append order is not a temporal guarantee."""
        if not self.timeline_enabled:
            return
        if self.light_timeline_enabled and lane != "main" and name not in {
            "preview_plan", "finalize_plan", "batch_identity"
        }:
            return
        self._append_timeline_events([self._timeline_event(
            name=name,
            lane=lane,
            start_ns=start_ns,
            end_ns=end_ns,
            iteration=iteration,
            target_iteration=target_iteration,
            timing_source=timing_source,
            **fields,
        )])

    def write_memory_point(
        self,
        *,
        iteration: int,
        phase: str,
        microbatch_index: int | None = None,
        microbatch_count: int | None = None,
        camera_uids: Iterable[int] | None = None,
        **fields,
    ) -> None:
        """Append a zero-duration CUDA allocator snapshot to the rank timeline.

        Memory points intentionally remain rank-local JSONL events: they are
        useful when a rank OOMs before the collective batch metric can be
        emitted, and do not belong on the global critical-path timeline.
        """
        if not self.detailed_timeline_enabled:
            return
        self.write_timeline_event(
            name="cuda_memory_point",
            lane="gpu",
            start_ns=time.perf_counter_ns(),
            iteration=int(iteration),
            timing_source="cuda_allocator_snapshot",
            phase=str(phase),
            microbatch_index=(
                None if microbatch_index is None else int(microbatch_index)
            ),
            microbatch_count=(
                None if microbatch_count is None else int(microbatch_count)
            ),
            camera_uids=(
                [] if camera_uids is None else [int(value) for value in camera_uids]
            ),
            **fields,
        )

    def write_io_events(self, events: Iterable[Dict[str, object]]) -> None:
        if not self.enabled:
            return
        if self._async_finalized:
            raise RuntimeError("Cannot record I/O events after metrics finalization")
        light_rows = []
        light_timeline_events = []
        for event in events:
            row = dict(event)
            row["rank"] = self.context.rank
            if self.summary_enabled:
                self._write_buffered(self.io_path, IO_FIELDS, row)
            elif self.light_timeline_enabled:
                light_rows.append(row)
            else:
                _append_tsv(self.io_path, IO_FIELDS, row)
            start_ns = row.get("start_ns")
            if self.timeline_enabled and start_ns is not None:
                timeline_fields = dict(
                    name=str(row.get("operation", "io")),
                    lane=str(row.get("lane", row.get("tier", "io"))),
                    start_ns=int(start_ns),
                    end_ns=(
                        None
                        if row.get("end_ns") is None
                        else int(row["end_ns"])
                    ),
                    iteration=row.get("origin_iteration"),
                    target_iteration=row.get("target_iteration"),
                    timing_source=str(
                        row.get("timing_source", "host_monotonic")
                    ),
                    thread_id=row.get("thread_id"),
                    blocks=row.get("blocks"),
                    bytes=row.get("bytes"),
                    tier=row.get("tier"),
                    status=row.get("status"),
                )
                if self.light_timeline_enabled:
                    light_timeline_events.append(self._timeline_event(**timeline_fields))
                else:
                    self.write_timeline_event(**timeline_fields)
            operation = str(row.get("operation", ""))
            field_spec = ASYNC_OPERATION_FIELDS.get(operation)
            if field_spec is None:
                continue
            attribution_field, blocks_field, bytes_field, time_field = field_spec
            iteration = row.get(attribution_field)
            if iteration is None:
                raise ValueError(
                    f"{operation} is missing required {attribution_field}"
                )
            values = self._async_by_iteration.setdefault(int(iteration), {})
            values[blocks_field] = (
                values.get(blocks_field, 0.0) + float(row.get("blocks", 0))
            )
            values[bytes_field] = (
                values.get(bytes_field, 0.0) + float(row.get("bytes", 0))
            )
            values[time_field] = (
                values.get(time_field, 0.0) + float(row.get("service_ms", 0.0))
            )
        if self.light_timeline_enabled:
            _append_tsv_rows(self.io_path, IO_FIELDS, light_rows)
            self._append_timeline_events(light_timeline_events)

    def write_state_prefetch_timeline(self, optimizer) -> None:
        """Drain local worker spans without collecting or waiting on ranks."""
        drain = getattr(optimizer, "drain_state_prefetch_timeline_events", None)
        if not callable(drain):
            return
        events = list(drain() or [])
        if self.summary_enabled:
            for item in events:
                if item["name"] != "state_encode_d2h_completed":
                    continue
                self._write_buffered(
                    self.rank_path.with_name(f"metrics_d2h_rank{self.context.rank}.tsv"),
                    ("payload_bytes_by_source_iteration", "payload_d2h_bytes", "sidecar_d2h_bytes"),
                    dict(payload_bytes_by_source_iteration=json.dumps(item["payload_bytes_by_source_iteration"]),
                         payload_d2h_bytes=item["payload_d2h_bytes"],
                         sidecar_d2h_bytes=item["sidecar_d2h_bytes"]),
                )
            return
        if not self.enabled:
            return
        output = []
        for event in events:
            fields = dict(event)
            target = int(fields.pop("target_iteration"))
            fields.pop("iteration", None)
            output.append(self._timeline_event(iteration=target, target_iteration=target, **fields))
        self._append_timeline_events(output)

    def write_state_prefetch_final(self, optimizer) -> None:
        """Persist final target snapshots after shutdown drains, without Gloo.

        Batch rows remain their original snapshots; these rank-local rows also
        retain stale work or drain events completed after that target's batch.
        """
        self.write_state_prefetch_timeline(optimizer)
        take = getattr(optimizer, "take_state_prefetch_metrics", None)
        if not self.enabled or not callable(take):
            return
        snapshots = take(None) or {}
        rows = [dict(target_iteration=int(target), rank=int(self.context.rank), finalized=1,
                     **{field: values.get(field, 0) for field in STATE_PREFETCH_FIELDS})
                for target, values in sorted(snapshots.items(), key=lambda pair: int(pair[0]))]
        path = self.rank_path.parent / f"metrics_state_prefetch_rank{self.context.rank}.tsv"
        _write_tsv(path, ("target_iteration", "rank", "finalized") + STATE_PREFETCH_FIELDS, rows)
        runtime_status = getattr(optimizer, "state_prefetch_runtime_status", None)
        if callable(runtime_status):
            proof = dict(runtime_status())
            proof.update(rank=int(self.context.rank), finalized=True)
            proof_path = self.rank_path.parent / f"state_prefetch_runtime_rank{self.context.rank}.json"
            proof_path.write_text(json.dumps(proof, indent=2, allow_nan=False) + "\n")

    def _write_buffered(self, path, fields, row):
        if self._closed:
            raise RuntimeError("Metrics stream already closed")
        if path not in self._streams:
            path.parent.mkdir(parents=True, exist_ok=True)
            handle = path.open("a+", newline="", encoding="utf-8", buffering=256 * 1024)
            try:
                handle.seek(0)
                header = next(csv.reader(handle, delimiter="\t"), None)
                if header is not None and header != list(fields):
                    raise ValueError(f"Incompatible metrics header in {path}")
                handle.seek(0, os.SEEK_END)
                writer = csv.DictWriter(handle, fields, delimiter="\t", extrasaction="ignore")
                if header is None:
                    writer.writeheader()
                self._streams[path] = (handle, writer)
            except BaseException:
                handle.close()
                raise
        self._streams[path][1].writerow(row)

    def flush(self):
        for handle, _ in self._streams.values():
            handle.flush()

    def close(self):
        with ExitStack() as stack:
            for handle, _ in self._streams.values():
                stack.callback(handle.close)
            self._streams.clear()
            self._closed = True

    def emit_batch(self, row, spans=()):
        """Time the entire foreground output path, including periodic flushes."""
        start = time.monotonic_ns()
        self.write_batch(row, spans=spans)
        self._emit_times[int(row["optimizer_step"])] = (time.monotonic_ns() - start) / 1e6

    def finalize_rank(self):
        """Fill current-step timing once all starts and output costs are known."""
        stream = self._streams.pop(self.rank_path, None)
        if stream:
            stream[0].close()
        if not self._emit_times:
            return
        def completed_rows():
            with self.rank_path.open(newline="", encoding="utf-8") as stream:
                reader = csv.DictReader(stream, delimiter="\t")
                row = next(reader, None)
                previous = None
                while row is not None:
                    following = next(reader, None)
                    step = int(row["optimizer_step"])
                    if previous is not None and step != previous + 1:
                        raise ValueError(f"Non-consecutive optimizer steps in {self.rank_path}")
                    previous = step
                    if step in self._emit_times:
                        row["metrics_emit_ms"] = self._emit_times[step]
                        if following:
                            if int(following["optimizer_step"]) != step + 1:
                                raise ValueError(f"Non-consecutive optimizer steps in {self.rank_path}")
                            cycle = (int(following["step_start_mono_ns"]) - int(row["step_start_mono_ns"])) / 1e6
                            if cycle <= 0:
                                raise ValueError("Non-increasing step start time")
                            row["cycle_ms"] = cycle
                            row["metrics_overhead_ratio"] = row["metrics_emit_ms"] / cycle
                    yield row
                    row = following
        _write_tsv(self.rank_path, BATCH_FIELDS, completed_rows())
        self._emit_times.clear()

    def finalize_global(self):
        """Run only on rank zero after all rank files have been published."""
        if not self.context.is_rank0:
            return
        root = self.rank_path.parent
        world = int(self.context.world_size)
        def merged_rows():
            with ExitStack() as stack:
                readers = []
                for rank in range(world):
                    directory = root if rank == 0 else root / f"rank_{rank}"
                    path = directory / f"metrics_batch_rank{rank}.tsv"
                    handle = stack.enter_context(path.open(newline="", encoding="utf-8"))
                    reader = csv.DictReader(handle, delimiter="\t")
                    if reader.fieldnames != BATCH_FIELDS:
                        raise ValueError(f"Incompatible metrics header in {path}")
                    readers.append(reader)
                previous = None
                for group in zip_longest(*readers):
                    if any(row is None for row in group):
                        raise ValueError("Incomplete rank metrics")
                    step = int(group[0]["optimizer_step"])
                    if previous is not None and step != previous + 1:
                        raise ValueError("Non-consecutive optimizer steps")
                    previous = step
                    for rank, row in enumerate(group):
                        if (int(row["rank"]) != rank or int(row["optimizer_step"]) != step
                                or row["iteration"] != group[0]["iteration"]):
                            raise ValueError(f"Mismatched metrics for rank {rank} step {step}")
                        for field in ("sync_compute_ready_mono_ns", "sync_step_done_mono_ns", "step_end_mono_ns"):
                            row[field] = int(row[field]) if row[field] else None
                    yield self._global_row(group)
                if previous is None:
                    raise ValueError("No batch metrics")
        _write_tsv(self.global_path, GLOBAL_FIELDS, merged_rows())

    def write_batch(self, row: Dict[str, object], *, spans=()) -> None:
        if not self.enabled:
            return
        rank_row = canonical_batch_row(row)
        rank_row["rank"] = self.context.rank
        if self.summary_enabled:
            self._write_buffered(self.rank_path, BATCH_FIELDS, rank_row)
            self._batch_count += 1
            if self._batch_count == 1 or self._batch_count % 20 == 0:
                self.flush()
            return
        if self.light_timeline_enabled:
            events = [self._timeline_event(
                name=name, lane="main", iteration=int(rank_row["iteration"]),
                optimizer_step=rank_row.get("optimizer_step"), start_ns=start, end_ns=end,
                timing_source="host_monotonic",
            ) for name, start, end in spans]
            events.append(self._timeline_event(
                name="batch_identity", lane="metadata", start_ns=time.perf_counter_ns(),
                end_ns=None, timing_source="host_monotonic", target_iteration=None,
                iteration=int(rank_row["iteration"]), optimizer_step=rank_row.get("optimizer_step"),
                pipeline_mode=rank_row.get("pipeline_mode"),
            ))
            self._append_timeline_events(events)
        _append_tsv(self.rank_path, BATCH_FIELDS, rank_row)
        rank_rows = self.context.all_gather_object(rank_row)
        if self.context.is_rank0:
            _append_tsv(self.global_path, GLOBAL_FIELDS, self._global_row(rank_rows))

    def _global_row(self, rank_rows):
        rank_row = rank_rows[0]
        global_row: Dict[str, object] = {
            "iteration": int(rank_row["iteration"]),
            "world_size": int(self.context.world_size),
        }
        for field in SUM_FIELDS:
            values = [value.get(field) for value in rank_rows]
            global_row[field] = (None if any(v is None or v == "" for v in values)
                                 else sum(float(v) for v in values))
        for field in GLOBAL_ONCE_FIELDS:
            raw_values = [value.get(field) for value in rank_rows]
            global_row[field] = (
                None if any(value is None or value == "" for value in raw_values)
                else max((float(value) for value in raw_values), default=0.0)
            )
        for field in GLOBAL_TEXT_ONCE_FIELDS:
            values = {str((value.get(field) or "")) for value in rank_rows}
            global_row[field] = values.pop() if len(values) == 1 else "mixed"
        for field in TIME_FIELDS:
            raw_values = [value.get(field) for value in rank_rows]
            if any(value is None or value == "" for value in raw_values):
                global_row[f"{field}_max"] = None
                global_row[f"{field}_mean"] = None
            else:
                values = [float(value) for value in raw_values]
                global_row[f"{field}_max"] = max(values, default=0.0)
                global_row[f"{field}_mean"] = (
                    sum(values) / len(values) if values else 0.0
                )
        for anchor, label in (("sync_compute_ready_mono_ns", "ready"),
                              ("sync_step_done_mono_ns", "done")):
            arrivals = [value.get(anchor) for value in rank_rows]
            valid = all(isinstance(v, int) for v in arrivals)
            global_row[f"sync_{label}_last_rank"] = (
                rank_rows[max(range(len(arrivals)), key=arrivals.__getitem__)]["rank"]
                if valid and arrivals else None)
            global_row[f"sync_{label}_spread_ms"] = (
                (max(arrivals) - min(arrivals)) / 1e6 if valid and arrivals else None)
        ends = [r.get("step_end_mono_ns") for r in rank_rows]
        global_row["end_last_rank"] = (
            rank_rows[max(range(len(ends)), key=ends.__getitem__)]["rank"]
            if all(isinstance(t, int) for t in ends) else None)
        return global_row

    def write_compaction(self, row: Dict[str, object]) -> None:
        if not self.enabled:
            return
        rank_row = dict(row)
        rank_row["rank"] = self.context.rank
        _append_tsv(
            self.compaction_rank_path,
            COMPACTION_FIELDS,
            rank_row,
        )
        rank_rows: List[Dict[str, object]] = self.context.all_gather_object(
            rank_row
        )
        if not self.context.is_rank0:
            return
        durations = [
            float(value.get("duration_ms", 0.0)) for value in rank_rows
        ]
        global_row = {
            "trigger": rank_row.get("trigger", ""),
            "iteration": int(rank_row["iteration"]),
            "world_size": int(self.context.world_size),
            "rounds": sum(
                int(value.get("rounds", 0)) for value in rank_rows
            ),
            "before_patches": sum(
                int(value.get("before_patches", 0)) for value in rank_rows
            ),
            "after_patches": sum(
                int(value.get("after_patches", 0)) for value in rank_rows
            ),
            "input_bytes": sum(
                int(value.get("input_bytes", 0)) for value in rank_rows
            ),
            "output_bytes": sum(
                int(value.get("output_bytes", 0)) for value in rank_rows
            ),
            "reclaimed_bytes": sum(
                int(value.get("reclaimed_bytes", 0)) for value in rank_rows
            ),
            "duration_ms_max": max(durations, default=0.0),
            "duration_ms_mean": (
                sum(durations) / len(durations) if durations else 0.0
            ),
            "actual_concurrency": max(
                int(value.get("actual_concurrency", 0))
                for value in rank_rows
            ),
        }
        _append_tsv(
            self.compaction_global_path,
            COMPACTION_GLOBAL_FIELDS,
            global_row,
        )

    def finalize_async_metrics(self) -> None:
        if not self.enabled or self._async_finalized:
            return
        self._async_finalized = True

        rank_payload = {
            int(iteration): dict(values)
            for iteration, values in self._async_by_iteration.items()
        }
        rank_rows = []
        for iteration in sorted(rank_payload):
            rank_rows.append(
                {
                    "iteration": iteration,
                    "rank": self.context.rank,
                    **rank_payload[iteration],
                }
            )
        _write_tsv(self.async_rank_path, ASYNC_FIELDS, rank_rows)

        gathered = self.context.all_gather_object(rank_payload)
        if not self.context.is_rank0:
            return

        iterations = sorted(
            {
                int(iteration)
                for payload in gathered
                for iteration in payload
            }
        )
        global_rows = []
        for iteration in iterations:
            per_rank = [
                payload.get(iteration, payload.get(str(iteration), {}))
                for payload in gathered
            ]
            global_row: Dict[str, object] = {
                "iteration": iteration,
                "world_size": int(self.context.world_size),
            }
            for field in ASYNC_SUM_FIELDS:
                global_row[field] = sum(
                    float(values.get(field, 0.0)) for values in per_rank
                )
            for field in ASYNC_TIME_FIELDS:
                values = [
                    float(rank_values.get(field, 0.0))
                    for rank_values in per_rank
                ]
                global_row[f"{field}_max"] = max(values, default=0.0)
                global_row[f"{field}_mean"] = (
                    sum(values) / len(values) if values else 0.0
                )
            global_rows.append(global_row)
        _write_tsv(
            self.async_global_path,
            ASYNC_GLOBAL_FIELDS,
            global_rows,
        )


class LegacyCudaMetricsCollector:
    """Defer legacy CUDA-event reads without adding a per-batch GPU sync.

    ``torch.cuda.Event.elapsed_time`` is only valid after its end event has
    completed.  The legacy engine records event pairs while submitting work and
    queues the row here.  Later batches opportunistically flush completed rows;
    shutdown performs the only blocking flush.  This keeps the measured
    ``batch_total_ms`` on the original foreground path.
    """

    def __init__(self, writer: DistributedMetricsWriter):
        self.writer = writer
        self._pending: List[tuple[Dict[str, object], Dict[str, List[Dict[str, object]]]]] = []

    def enqueue(
        self,
        row: Dict[str, object],
        cuda_ranges: Dict[str, List[Dict[str, object]]],
    ) -> None:
        if not self.writer.enabled:
            return
        normalized = dict(row)
        for old, new in LEGACY_TO_BATCH.items():
            if old in row and new not in row:
                normalized[new] = row[old]
        cuda_ranges = {LEGACY_TO_BATCH.get(key, key): value for key, value in cuda_ranges.items()}
        self._pending.append((normalized, cuda_ranges))
        self.flush_ready()

    def flush_ready(self) -> None:
        while self._pending:
            row, cuda_ranges = self._pending[0]
            if any(
                not spec["end"].query()
                for specs in cuda_ranges.values()
                for spec in specs
            ):
                return
            self._pending.pop(0)
            self._write_resolved(row, cuda_ranges)

    def finalize(self) -> None:
        """Resolve the remaining rows during shutdown only."""
        for _, cuda_ranges in self._pending:
            for specs in cuda_ranges.values():
                for spec in specs:
                    spec["end"].synchronize()
        self.flush_ready()

    def _write_resolved(
        self,
        row: Dict[str, object],
        cuda_ranges: Dict[str, List[Dict[str, object]]],
    ) -> None:
        for field, specs in cuda_ranges.items():
            total_ms = 0.0
            for spec in specs:
                duration_ms = float(spec["start"].elapsed_time(spec["end"]))
                total_ms += duration_ms
                start_ns = spec.get("start_ns")
                if start_ns is not None:
                    self.writer.write_timeline_event(
                        name=str(spec.get("name", field)),
                        lane=str(spec.get("lane", "gpu")),
                        start_ns=int(start_ns),
                        end_ns=int(start_ns) + round(duration_ms * 1e6),
                        iteration=row.get("iteration"),
                        timing_source="host_submit_plus_cuda_event",
                        detail=spec.get("detail"),
                    )
            row[field] = total_ms

        if normalize_pipeline_mode(row.get("pipeline_mode", "off")) == "micro":
            # Micro Pipeline's forward/backward values are request latencies and overlap.
            # Preserve the engine's resolved union when a row passes through
            # this deferred writer. Otherwise resolve the same union directly.
            if "gpu_union_train_ms" not in row:
                intervals = [
                    (spec["start"], spec["end"])
                    for field in (
                        "gpu_union_forward_ms", "gpu_stage_loss_ms", "gpu_union_backward_ms", "gpu_stage_opt_ms",
                    )
                    for spec in cuda_ranges.get(field, [])
                ]
                row["gpu_union_train_ms"] = (
                    cuda_interval_union_ms(intervals[0][0], intervals)
                    if intervals else 0.0
                )
        else:
            row["gpu_union_train_ms"] = (
                float(row.get("gpu_union_forward_ms", 0.0))
                + float(row.get("gpu_stage_loss_ms", 0.0))
                + float(row.get("gpu_union_backward_ms", 0.0))
                + float(row.get("gpu_stage_opt_ms", 0.0))
            )
        self.writer.write_batch(row)


def get_distributed_metrics_writer(gaussians, context) -> DistributedMetricsWriter:
    writer = getattr(gaussians, "_tide_distributed_metrics_writer", None)
    if writer is None:
        writer = DistributedMetricsWriter(args=gaussians.args, context=context)
        gaussians._tide_distributed_metrics_writer = writer
    return writer


def get_legacy_cuda_metrics_collector(gaussians, context) -> LegacyCudaMetricsCollector:
    collector = getattr(gaussians, "_tide_legacy_cuda_metrics_collector", None)
    if collector is None:
        collector = LegacyCudaMetricsCollector(
            get_distributed_metrics_writer(gaussians, context)
        )
        gaussians._tide_legacy_cuda_metrics_collector = collector
    return collector
