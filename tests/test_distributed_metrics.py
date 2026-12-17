import csv
from contextlib import nullcontext
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from strategies.tide_engine.distributed_metrics import (
    BATCH_FIELDS,
    GLOBAL_ONCE_FIELDS,
    SUM_FIELDS,
    DistributedMetricsWriter,
    LegacyCudaMetricsCollector,
    cuda_interval_union_ms,
)


class _Context:
    rank = 0
    world_size = 2
    is_rank0 = True

    def all_gather_object(self, value):
        if value and all(isinstance(key, int) for key in value):
            peer = {
                33: {
                    "ssd_future_read_blocks": 3,
                    "ssd_future_read_bytes": 300,
                    "prefetch_ssd_ms": 6.0,
                    "gpu_d2h_blocks": 1,
                    "gpu_d2h_bytes": 50,
                    "gpu_d2h_ms": 2.0,
                }
            }
            return [value, peer]
        peer = dict(value)
        peer["rank"] = 1
        if "trigger" in value:
            peer["rounds"] = 3
            peer["input_bytes"] = 300
            peer["output_bytes"] = 200
            peer["reclaimed_bytes"] = 100
            peer["duration_ms"] = 8.0
        peer["gpu_stage_opt_ms"] = 8.0
        return [value, peer]


class _SingleRankContext:
    rank = 0
    world_size = 1
    is_rank0 = True

    def all_gather_object(self, value):
        return [value]


class _Event:
    def __init__(self, elapsed_ms, ready=False):
        self.elapsed_ms = elapsed_ms
        self.ready = ready

    def query(self):
        return self.ready

    def synchronize(self):
        self.ready = True

    def elapsed_time(self, end):
        assert end.ready
        return self.elapsed_ms


def _read_rows(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


class DistributedMetricsTest(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch('strategies.tide_engine.distributed_metrics.tide_range',
                             side_effect=lambda name: nullcontext())
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_uncapped_schema_and_global_aggregation(self):
        once = {
            "cap_uncapped_active_set": 1,
            "cap_global_blocks": -1,
            "cap_per_rank_blocks": 0,
        }
        summed = {
            "blk_rank_active_missing": 2,
            "blk_rank_inactive_resident": 3,
            "cap_opt_slot_blocks": 5,
            "mem_cuda_alloc_bytes": 100,
            "mem_cuda_reserved_bytes": 200,
            "mem_cuda_peak_alloc_bytes": 300,
            "mem_cuda_peak_reserved_bytes": 400,
        }
        self.assertEqual(len(once) + len(summed), 10)
        for field in once.keys() | summed.keys():
            self.assertEqual(BATCH_FIELDS.count(field), 1, field)
        self.assertTrue(once.keys() <= GLOBAL_ONCE_FIELDS)
        self.assertTrue(summed.keys() <= SUM_FIELDS)
        self.assertFalse(once.keys() & SUM_FIELDS)
        self.assertFalse(summed.keys() & GLOBAL_ONCE_FIELDS)
        context = _Context()
        local = {"iteration": 17, **once, **summed}
        peer = {**local, "rank": 1, **{key: value * 3 for key, value in summed.items()}}
        context.all_gather_object = mock.Mock(side_effect=lambda row: [row, peer])
        with tempfile.TemporaryDirectory() as directory:
            writer = DistributedMetricsWriter(args=SimpleNamespace(
                log_folder=directory, tide_detailed_metrics=True), context=context)
            writer.write_batch(local)
            rank_row, = _read_rows(writer.rank_path)
            global_row, = _read_rows(writer.global_path)
            for field, value in {**once, **summed}.items():
                self.assertEqual(float(rank_row[field]), value, field)
            for field, value in once.items():
                self.assertEqual(float(global_row[field]), value, field)
            for field, value in summed.items():
                self.assertEqual(float(global_row[field]), value * 4, field)

    def test_unmeasured_plan_differences_stay_blank_in_rank_and_global_tsv(self):
        with tempfile.TemporaryDirectory() as directory:
            writer = DistributedMetricsWriter(
                args=SimpleNamespace(log_folder=directory, tide_light_timeline=True,
                                     tide_detailed_metrics=False), context=_Context())
            writer.write_batch({
                "iteration": 65, "optimizer_step": 2, "bg_plan_resolution": "active_refresh",
                "blk_pred_missing": None, "blk_pred_extra": None,
                "blk_pred_replanned": 0,
            })
            for filename in ("metrics_batch_rank0.tsv", "metrics_batch_global.tsv"):
                row = _read_rows(Path(directory) / filename)[0]
                self.assertEqual(row["bg_plan_resolution"], "active_refresh")
                self.assertEqual(row["blk_pred_missing"], "")
                self.assertEqual(row["blk_pred_extra"], "")
                self.assertEqual(float(row["blk_pred_replanned"]), 0)
            writer.write_batch({
                "iteration": 129, "optimizer_step": 3, "bg_plan_resolution": "full_requested",
                "blk_pred_missing": 2, "blk_pred_extra": 1,
                "blk_pred_replanned": 1,
            })
            row = _read_rows(Path(directory) / "metrics_batch_global.tsv")[1]
            self.assertEqual(row["bg_plan_resolution"], "full_requested")
            self.assertEqual(row["blk_pred_missing"], "2.0")
            self.assertEqual(row["blk_pred_extra"], "1.0")

    def test_light_and_detailed_timeline_flags_are_exclusive(self):
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(
                log_folder=directory,
                tide_light_timeline=True,
                tide_detailed_metrics=True,
            )
            with self.assertRaisesRegex(ValueError, "mutually exclusive"):
                DistributedMetricsWriter(args=args, context=_SingleRankContext())

    def test_light_timeline_keeps_batch_identity_and_batches_io_writes(self):
        with tempfile.TemporaryDirectory() as directory:
            writer = DistributedMetricsWriter(
                args=SimpleNamespace(
                    log_folder=directory,
                    tide_light_timeline=True,
                    tide_detailed_metrics=False,
                ),
                context=_SingleRankContext(),
            )
            self.assertTrue(writer.enabled)
            self.assertFalse(writer.detailed_timeline_enabled)
            writer.write_memory_point(iteration=1, phase="batch_start")
            writer.write_batch({
                "iteration": 1,
                "optimizer_step": 1,
                "local_cameras": 16,
                "pipeline_mode": "micro",
                "gpu_stage_c1_wait_ms": None,
            })
            with open(Path(directory) / "timeline_events_rank0.jsonl", encoding="utf-8") as handle:
                identity = json.loads(handle.readline())
                self.assertEqual(handle.readline(), "")
            self.assertEqual(identity["name"], "batch_identity")
            self.assertEqual(identity["rank"], 0)
            self.assertGreater(identity["pid"], 0)
            self.assertEqual(identity["optimizer_step"], 1)
            writer.write_timeline_event(
                name="Tide:S1:MB0:C2", lane="nccl",
                start_ns=100, end_ns=120, iteration=1,
            )
            writer.write_timeline_event(
                name="finalize_plan", lane="cpu",
                start_ns=120, end_ns=130, iteration=1,
            )
            self.assertEqual(
                _read_rows(Path(directory) / "metrics_batch_rank0.tsv")[0]["gpu_stage_c1_wait_ms"],
                "",
            )
            self.assertEqual(
                _read_rows(Path(directory) / "metrics_batch_global.tsv")[0]["gpu_stage_c1_wait_ms_max"],
                "",
            )

            rows = [
                {
                    "operation": "ssd_read_future",
                    "tier": "ssd",
                    "lane": "ssd",
                    "origin_iteration": 1,
                    "target_iteration": 65,
                    "blocks": 2,
                    "bytes": 200,
                    "service_ms": 0.02,
                    "start_ns": 2_000,
                    "end_ns": 2_020,
                    "thread_id": 99,
                },
                {
                    "operation": "prefetch_end_to_end",
                    "tier": "ssd_to_ram",
                    "lane": "cpu",
                    "origin_iteration": 1,
                    "target_iteration": 65,
                    "blocks": 2,
                    "bytes": 0,
                    "service_ms": 0.04,
                    "start_ns": 1_990,
                    "end_ns": 2_030,
                    "thread_id": 99,
                    "status": "cache_ready",
                },
            ]
            with mock.patch("builtins.open", wraps=open) as opened:
                writer.write_io_events(rows)
            self.assertEqual(opened.call_count, 2)
            io_rows = _read_rows(Path(directory) / "metrics_io_rank0.tsv")
            self.assertEqual([row["operation"] for row in io_rows], [
                "ssd_read_future", "prefetch_end_to_end",
            ])
            with open(Path(directory) / "timeline_events_rank0.jsonl", encoding="utf-8") as handle:
                events = [json.loads(line) for line in handle]
            self.assertEqual([event["name"] for event in events], [
                "batch_identity", "finalize_plan", "ssd_read_future",
                "prefetch_end_to_end",
            ])
            self.assertEqual(events[2]["target_iteration"], 65)
            self.assertEqual(events[2]["thread_id"], 99)
            self.assertEqual(events[2]["bytes"], 200)
            self.assertEqual(events[3]["status"], "cache_ready")
            writer.finalize_async_metrics()
            async_rows = _read_rows(
                Path(directory) / "metrics_async_iteration_rank0.tsv"
            )
            self.assertEqual(async_rows[0]["iteration"], "65")
            self.assertEqual(async_rows[0]["ssd_future_read_blocks"], "2.0")
            with self.assertRaisesRegex(RuntimeError, "after metrics finalization"):
                writer.write_io_events(rows)

    def test_light_collector_keeps_batch_metric_without_gpu_stage_event(self):
        class Event:
            def __init__(self, ms):
                self.ms = ms

            def query(self):
                return True

            def elapsed_time(self, other):
                return other.ms - self.ms

        with tempfile.TemporaryDirectory() as directory:
            writer = DistributedMetricsWriter(
                args=SimpleNamespace(
                    log_folder=directory,
                    tide_light_timeline=True,
                    tide_detailed_metrics=False,
                ),
                context=_SingleRankContext(),
            )
            collector = LegacyCudaMetricsCollector(writer)
            collector.enqueue(
                {"iteration": 1, "pipeline_mode": "micro",
                 "gpu_stage_c1_wait_ms": None, "gpu_union_train_ms": 3.0},
                {"gpu_union_forward_ms": [{
                    "start": Event(0.0), "end": Event(3.0),
                    "start_ns": 1_000, "name": "projection",
                }]},
            )
            row = _read_rows(Path(directory) / "metrics_batch_rank0.tsv")[0]
            self.assertEqual(row["gpu_union_forward_ms"], "3.0")
            self.assertEqual(row["gpu_stage_c1_wait_ms"], "")
            self.assertEqual(
                _read_rows(Path(directory) / "metrics_batch_global.tsv")[0]
                ["gpu_stage_c1_wait_ms_max"],
                "",
            )
            with open(Path(directory) / "timeline_events_rank0.jsonl", encoding="utf-8") as handle:
                self.assertEqual([json.loads(line)["name"] for line in handle], [
                    "batch_identity",
                ])

    def test_deferred_writer_preserves_resolved_micro_pipeline_training_union(self):
        for mode in ("micro", "pc1"):
            with self.subTest(mode=mode):
                writer = SimpleNamespace(enabled=True, write_batch=mock.Mock())
                collector = LegacyCudaMetricsCollector(writer)
                collector.enqueue({
                    "pipeline_mode": mode, "gpu_union_train_ms": 7.0,
                    "gpu_union_forward_ms": 6.0, "gpu_stage_loss_ms": 2.0,
                    "gpu_union_backward_ms": 5.0, "gpu_stage_opt_ms": 1.0,
                }, {})
                self.assertEqual(writer.write_batch.call_args.args[0]["gpu_union_train_ms"], 7.0)

    def test_deferred_micro_pipeline_writer_uses_event_union_when_unresolved(self):
        class Event:
            def __init__(self, ms):
                self.ms = ms

            def query(self):
                return True

            def elapsed_time(self, other):
                return other.ms - self.ms

        for mode in ("micro", "pc1"):
            with self.subTest(mode=mode):
                writer = SimpleNamespace(enabled=True, write_batch=mock.Mock())
                collector = LegacyCudaMetricsCollector(writer)
                collector.enqueue({"pipeline_mode": mode}, {
                    "gpu_union_forward_ms": [{"start": Event(0), "end": Event(6)}],
                    "gpu_stage_loss_ms": [{"start": Event(5), "end": Event(7)}],
                    "gpu_union_backward_ms": [{"start": Event(6), "end": Event(11)}],
                    "gpu_stage_opt_ms": [{"start": Event(12), "end": Event(13)}],
                })
                self.assertEqual(writer.write_batch.call_args.args[0]["gpu_union_train_ms"], 12.0)

    def test_cuda_union_reuses_offsets_for_the_same_batch(self):
        class Event:
            def __init__(self, ms):
                self.ms = ms
                self.reads = 0

            def elapsed_time(self, other):
                self.reads += 1
                return other.ms - self.ms

        anchor, first, shared, last = map(Event, (7, 5, 8, 11))
        offsets = {}
        self.assertEqual(cuda_interval_union_ms(anchor, [(first, shared)], offsets=offsets), 3)
        self.assertEqual(cuda_interval_union_ms(anchor, [(first, shared), (shared, last)],
                                                offsets=offsets), 6)
        self.assertEqual(anchor.reads, 3)

    def test_cuda_union_excludes_double_counting_across_streams(self):
        class Event:
            def __init__(self, ms):
                self.ms = ms

            def elapsed_time(self, other):
                return other.ms - self.ms

        anchor = Event(100)
        # Intervals before the anchor, overlapping intervals, and a gap.
        # Union is 2 + 10 + 3, not the sum 22.
        intervals = [(98, 100), (100, 106), (103, 110), (106, 110), (112, 115)]
        self.assertEqual(cuda_interval_union_ms(
            anchor, [(Event(a), Event(b)) for a, b in intervals]
        ), 15.0)
        self.assertEqual(cuda_interval_union_ms(anchor, []), 0.0)
        with self.assertRaisesRegex(ValueError, "ends before"):
            cuda_interval_union_ms(anchor, [(Event(102), Event(101))])

    def test_backward_trace_fields_survive_rank_and_global_output(self):
        with tempfile.TemporaryDirectory() as directory:
            writer = DistributedMetricsWriter(
                args=SimpleNamespace(log_folder=directory, tide_detailed_metrics=True),
                context=_Context(),
            )
            stages = {
                "gpu_stage_grad_interm_ms": 2.0, "gpu_stage_c2_ms": 3.0,
                "gpu_stage_grad_final_ms": 4.0, "gpu_stage_c1_wait_ms": 0.5,
            }
            writer.write_batch({"iteration": 1, **stages})
            local = _read_rows(Path(directory) / "metrics_batch_rank0.tsv")[0]
            global_row = _read_rows(Path(directory) / "metrics_batch_global.tsv")[0]
            for key, value in stages.items():
                self.assertEqual(float(local[key]), value)
                self.assertEqual(float(global_row[key + "_max"]), value)
            writer.write_timeline_event(
                name="Tide:S1:MB0:C2", lane="nccl", start_ns=100, end_ns=125,
                iteration=1, stage="C2", scope="autograd_node",
                node_name="_AlltoAllBackward", stream_id=7, microbatch_index=0,
                timing_source="cuda_event_relative_to_batch_anchor",
            )
            event = json.loads((Path(directory) / "timeline_events_rank0.jsonl").read_text())
            self.assertEqual(event["stage"], "C2")
            self.assertEqual(event["stream_id"], 7)
            self.assertEqual(event["duration_ns"], 25)

    def test_grad_sample_rows_accepts_all_rows_sentinel(self):
        with tempfile.TemporaryDirectory() as directory:
            writer = DistributedMetricsWriter(
                args=SimpleNamespace(
                    log_folder=directory,
                    tide_grad_zero_metrics=True,
                    tide_grad_sample_rows=-1,
                ),
                context=_SingleRankContext(),
            )
            self.assertEqual(writer.grad_sample_rows, -1)

    def test_grad_zero_metrics_write_rank_and_global_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            writer = DistributedMetricsWriter(
                args=SimpleNamespace(
                    log_folder=directory,
                    tide_detailed_metrics=False,
                    tide_grad_zero_metrics=True,
                    tide_grad_zero_metrics_interval=2,
                ),
                context=_Context(),
            )
            self.assertTrue(writer.should_write_grad_zero(4))
            self.assertFalse(writer.should_write_grad_zero(5))
            writer.write_grad_zero(
                {
                    "iteration": 4,
                    "optimizer_step": 4,
                    "near_zero_threshold": 1e-8,
                    "projection_cull_unique_gaussians": 3,
                    "projection_cull_parameter_elements": 177,
                    "projection_cull_zero_gradient_elements": 111,
                    "projection_cull_all_zero_gradient_gaussians": 1,
                    "projection_cull_zero_gradient_elements_52_gaussians": 1,
                    "would_drop_nonzero_gradient_gaussians": 2,
                }
            )
            rank_rows = _read_rows(Path(directory) / "metrics_grad_zero_rank0.tsv")
            global_rows = _read_rows(Path(directory) / "metrics_grad_zero_global.tsv")
            self.assertEqual(rank_rows[0]["projection_cull_zero_gradient_elements"], "111")
            self.assertEqual(global_rows[0]["world_size"], "2")
            self.assertEqual(global_rows[0]["projection_cull_unique_gaussians"], "6")
            self.assertEqual(global_rows[0]["projection_cull_zero_gradient_elements_52_gaussians"], "2")
            self.assertEqual(
                global_rows[0]["would_drop_nonzero_gradient_gaussians"], "4"
            )

    def test_partial_grad_metrics_write_weighted_rank_and_global_ratio(self):
        with tempfile.TemporaryDirectory() as directory:
            writer = DistributedMetricsWriter(
                args=SimpleNamespace(
                    log_folder=directory,
                    tide_partial_grad_metrics=True,
                    tide_grad_zero_metrics_interval=2,
                ),
                context=_Context(),
            )
            self.assertTrue(writer.should_write_partial_grad(4))
            self.assertFalse(writer.should_write_partial_grad(5))
            writer.write_partial_grad(
                iteration=8,
                optimizer_step=4,
                partial_records_total=10,
                partial_records_all_zero=4,
            )
            rank_rows = _read_rows(
                Path(directory) / "metrics_partial_grad_rank0.tsv"
            )
            global_rows = _read_rows(
                Path(directory) / "metrics_partial_grad_global.tsv"
            )
            self.assertEqual(rank_rows[0]["partial_records_nonzero"], "6")
            self.assertEqual(rank_rows[0]["partial_exact_zero_ratio"], "0.4")
            self.assertEqual(global_rows[0]["partial_records_total"], "20")
            self.assertEqual(global_rows[0]["partial_records_all_zero"], "8")
            self.assertEqual(global_rows[0]["partial_records_nonzero"], "12")
            self.assertEqual(global_rows[0]["partial_exact_zero_ratio"], "0.4")

    def test_partial_grad_metrics_reject_invalid_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            writer = DistributedMetricsWriter(
                args=SimpleNamespace(
                    log_folder=directory,
                    tide_partial_grad_metrics=True,
                ),
                context=_SingleRankContext(),
            )
            with self.assertRaises(ValueError):
                writer.write_partial_grad(
                    iteration=1,
                    optimizer_step=1,
                    partial_records_total=2,
                    partial_records_all_zero=3,
                )

    def test_partial_grad_metrics_disabled_writes_no_file(self):
        with tempfile.TemporaryDirectory() as directory:
            writer = DistributedMetricsWriter(
                args=SimpleNamespace(
                    log_folder=directory,
                    tide_partial_grad_metrics=False,
                ),
                context=_SingleRankContext(),
            )
            self.assertFalse(writer.should_write_partial_grad(1))
            writer.write_partial_grad(
                iteration=1,
                optimizer_step=1,
                partial_records_total=1,
                partial_records_all_zero=1,
            )
            self.assertFalse(
                (Path(directory) / "metrics_partial_grad_rank0.tsv").exists()
            )

    def test_legacy_collector_defers_cuda_read_and_writes_single_rank_schema(self):
        with tempfile.TemporaryDirectory() as directory:
            writer = DistributedMetricsWriter(
                args=SimpleNamespace(
                    log_folder=directory,
                    tide_detailed_metrics=True,
                ),
                context=_SingleRankContext(),
            )
            collector = LegacyCudaMetricsCollector(writer)
            forward_start = _Event(3.0, ready=True)
            forward_end = _Event(3.0, ready=False)
            backward_start = _Event(4.0, ready=True)
            backward_end = _Event(4.0, ready=False)
            adam_start = _Event(2.0, ready=True)
            adam_end = _Event(2.0, ready=False)
            collector.enqueue(
                {
                    "iteration": 1,
                    "local_cameras": 64,
                    "bg_plan_cull_backend": "cpu",
                    "next_plan_target_iteration": 65,
                    "next_plan_service_ms": 1.25,
                },
                {
                    "gpu_union_forward_ms": [{
                        "start": forward_start,
                        "end": forward_end,
                        "start_ns": 100,
                        "name": "gaussian_cull_forward",
                    }],
                    "gpu_union_backward_ms": [{
                        "start": backward_start,
                        "end": backward_end,
                        "start_ns": 200,
                        "name": "backward",
                    }],
                    "gpu_stage_opt_ms": [{
                        "start": adam_start,
                        "end": adam_end,
                        "start_ns": 300,
                        "name": "adam",
                    }],
                },
            )
            self.assertFalse((Path(directory) / "metrics_batch_rank0.tsv").exists())

            forward_end.ready = True
            backward_end.ready = True
            adam_end.ready = True
            collector.flush_ready()

            rank_rows = _read_rows(Path(directory) / "metrics_batch_rank0.tsv")
            global_rows = _read_rows(Path(directory) / "metrics_batch_global.tsv")
            self.assertEqual(rank_rows[0]["gpu_union_forward_ms"], "3.0")
            self.assertEqual(rank_rows[0]["gpu_union_backward_ms"], "4.0")
            self.assertEqual(rank_rows[0]["gpu_stage_opt_ms"], "2.0")
            self.assertEqual(rank_rows[0]["gpu_union_train_ms"], "9.0")
            self.assertFalse((Path(directory) / "metrics_legacy_batch_rank0.tsv").exists())
            self.assertNotIn("next_plan_target_iteration", rank_rows[0])
            self.assertEqual(global_rows[0]["world_size"], "1")

    def test_timeline_events_preserve_host_clock_intervals(self):
        with tempfile.TemporaryDirectory() as directory:
            writer = DistributedMetricsWriter(
                args=SimpleNamespace(
                    log_folder=directory,
                    tide_detailed_metrics=True,
                ),
                context=_Context(),
            )
            writer.write_timeline_event(
                name="preview_plan",
                lane="cpu",
                start_ns=1_000,
                end_ns=1_025,
                iteration=1,
                target_iteration=5,
            )
            writer.write_io_events(
                [
                    {
                        "operation": "ssd_read_future",
                        "tier": "ssd",
                        "lane": "ssd",
                        "origin_iteration": 1,
                        "target_iteration": 5,
                        "blocks": 2,
                        "bytes": 200,
                        "service_ms": 0.02,
                        "start_ns": 2_000,
                        "end_ns": 2_020,
                        "thread_id": 99,
                    }
                ]
            )

            with open(
                Path(directory) / "timeline_events_rank0.jsonl",
                encoding="utf-8",
            ) as handle:
                events = [json.loads(line) for line in handle]

            self.assertEqual([event["name"] for event in events], [
                "preview_plan",
                "ssd_read_future",
            ])
            self.assertEqual(events[0]["duration_ns"], 25)
            self.assertEqual(events[1]["lane"], "ssd")
            self.assertEqual(events[1]["thread_id"], 99)

    def test_memory_points_are_rank_local_and_detailed_only(self):
        with tempfile.TemporaryDirectory() as directory:
            writer = DistributedMetricsWriter(
                args=SimpleNamespace(
                    log_folder=directory,
                    tide_detailed_metrics=True,
                ),
                context=_SingleRankContext(),
            )
            writer.write_memory_point(
                iteration=65,
                phase="after_backward",
                microbatch_index=2,
                microbatch_count=4,
                camera_uids=[17, 23],
                active_gaussians=1234,
                rank_active_blocks=12,
                rank_resident_blocks=18,
                gpu_slot_capacity_blocks=32,
                cuda_allocated_bytes=100,
                cuda_reserved_bytes=200,
                cuda_peak_allocated_bytes=300,
                cuda_peak_reserved_bytes=400,
                cuda_free_bytes=500,
                cuda_total_bytes=600,
            )
            with open(
                Path(directory) / "timeline_events_rank0.jsonl",
                encoding="utf-8",
            ) as handle:
                events = [json.loads(line) for line in handle]

            self.assertEqual(len(events), 1)
            event = events[0]
            self.assertEqual(event["name"], "cuda_memory_point")
            self.assertEqual(event["lane"], "gpu")
            self.assertEqual(event["duration_ns"], 0)
            self.assertEqual(event["phase"], "after_backward")
            self.assertEqual(event["microbatch_index"], 2)
            self.assertEqual(event["microbatch_count"], 4)
            self.assertEqual(event["camera_uids"], [17, 23])
            self.assertEqual(event["cuda_peak_allocated_bytes"], 300)

            disabled_writer = DistributedMetricsWriter(
                args=SimpleNamespace(
                    log_folder=directory,
                    tide_detailed_metrics=False,
                ),
                context=_SingleRankContext(),
            )
            disabled_writer.write_memory_point(
                iteration=65,
                phase="batch_start",
                cuda_allocated_bytes=1,
            )
            with open(
                Path(directory) / "timeline_events_rank0.jsonl",
                encoding="utf-8",
            ) as handle:
                self.assertEqual(len(list(handle)), 1)

    def test_async_io_uses_causal_iteration_and_global_aggregation(self):
        with tempfile.TemporaryDirectory() as directory:
            writer = DistributedMetricsWriter(
                args=SimpleNamespace(
                    log_folder=directory,
                    tide_detailed_metrics=True,
                ),
                context=_Context(),
            )
            writer.write_io_events(
                [
                    {
                        "operation": "ssd_read_future",
                        "tier": "ssd",
                        "origin_iteration": 1,
                        "target_iteration": 33,
                        "blocks": 2,
                        "bytes": 200,
                        "service_ms": 4.0,
                    },
                    {
                        "operation": "cpu_materialize_future",
                        "tier": "cpu_cache",
                        "origin_iteration": 1,
                        "target_iteration": 33,
                        "blocks": 2,
                        "bytes": 200,
                        "service_ms": 1.0,
                    }
                ]
            )
            row = {
                "iteration": 33,
                "optimizer_algorithm": "adam",
                "optimizer_step": 2,
                "blk_pred_stream_in": 5,
                "blk_pred_missing": 1,
                "blk_pred_extra": 2,
                "blk_pred_replanned": 1,
                "bg_plan_repair_ms": 4.0,
                "bg_plan_exact_ms": 3.0,
                "bg_plan_cull_backend": "gpu",
                "bg_plan_cull_gpu_kernel_ms": 1.5,
                "bg_plan_cull_gpu_d2h_ms": 0.5,
                "blk_cull_cache_hit_cams": 2,
                "blk_cull_gpu_cams": 3,
                "blk_cull_output": 12,
                "cap_gpu_slot_blocks": 4,
                "cap_gpu_slot_growth_blocks": 1,
                "blk_rank_grad_active": 3,
                "gs_owner_active": 100,
                "gs_collective_participating": 101,
                "gs_zero_opacity_sentinel": 1,
                "gs_touched": 80,
                "blk_updated": 2,
                "gs_opt_touched_rows": 80,
                "gs_opt_cold_rows": 5,
                "gs_clipped_values": 7,
                "xfer_param_admit_h2d_bytes": 400,
                "wall_param_load_ms": 7.0,
                "sub_param_ssd_urgent_ms": 1.5,
                "sub_param_inflight_wait_ms": 1.0,
                "gpu_stage_opt_ms": 6.0,
            }
            writer.write_batch(row)
            writer.write_batch({**row, "iteration": 35})
            writer.write_io_events(
                [
                    {
                        "operation": "gpu_d2h",
                        "tier": "gpu_to_cpu",
                        "origin_iteration": 33,
                        "target_iteration": None,
                        "blocks": 2,
                        "bytes": 200,
                        "service_ms": 3.0,
                    }
                ]
            )
            writer.finalize_async_metrics()

            rank_rows = _read_rows(
                Path(directory) / "metrics_batch_rank0.tsv"
            )
            self.assertNotIn("ssd_future_read_blocks", rank_rows[0])

            global_rows = _read_rows(
                Path(directory) / "metrics_batch_global.tsv"
            )
            self.assertEqual(global_rows[0]["cap_gpu_slot_blocks"], "8.0")
            self.assertEqual(global_rows[0]["cap_gpu_slot_growth_blocks"], "2.0")
            self.assertEqual(rank_rows[0]["optimizer_algorithm"], "adam")
            self.assertEqual(global_rows[0]["optimizer_algorithm"], "adam")
            self.assertEqual(global_rows[0]["optimizer_step"], "2.0")
            self.assertEqual(global_rows[0]["blk_rank_grad_active"], "6.0")
            self.assertEqual(global_rows[0]["gs_owner_active"], "200.0")
            self.assertEqual(
                global_rows[0]["gs_collective_participating"], "202.0"
            )
            self.assertEqual(global_rows[0]["gs_zero_opacity_sentinel"], "2.0")
            self.assertEqual(global_rows[0]["gs_opt_touched_rows"], "160.0")
            self.assertEqual(global_rows[0]["gs_clipped_values"], "14.0")
            self.assertEqual(global_rows[0]["xfer_param_admit_h2d_bytes"], "800.0")
            self.assertEqual(global_rows[0]["blk_pred_stream_in"], "5.0")
            self.assertEqual(global_rows[0]["blk_pred_missing"], "1.0")
            self.assertEqual(global_rows[0]["blk_pred_extra"], "2.0")
            self.assertEqual(global_rows[0]["blk_pred_replanned"], "1.0")
            self.assertEqual(rank_rows[0]["bg_plan_cull_backend"], "gpu")
            self.assertEqual(global_rows[0]["bg_plan_cull_backend"], "gpu")
            self.assertEqual(global_rows[0]["blk_cull_gpu_cams"], "6.0")
            self.assertEqual(global_rows[0]["blk_cull_output"], "24.0")
            self.assertEqual(global_rows[0]["bg_plan_cull_gpu_kernel_ms_max"], "1.5")
            self.assertEqual(global_rows[0]["bg_plan_cull_gpu_d2h_ms_mean"], "0.5")
            self.assertEqual(global_rows[0]["wall_param_load_ms_max"], "7.0")
            self.assertEqual(global_rows[0]["sub_param_ssd_urgent_ms_max"], "1.5")
            self.assertEqual(global_rows[0]["sub_param_inflight_wait_ms_mean"], "1.0")
            self.assertEqual(global_rows[0]["bg_plan_repair_ms_max"], "4.0")
            self.assertEqual(
                global_rows[0]["bg_plan_exact_ms_mean"], "3.0"
            )
            self.assertEqual(global_rows[0]["gpu_stage_opt_ms_max"], "8.0")
            self.assertEqual(global_rows[0]["gpu_stage_opt_ms_mean"], "7.0")

            async_rank = _read_rows(
                Path(directory) / "metrics_async_iteration_rank0.tsv"
            )
            self.assertEqual(async_rank[0]["iteration"], "33")
            self.assertEqual(async_rank[0]["ssd_future_read_blocks"], "2.0")
            self.assertEqual(async_rank[0]["ssd_future_read_bytes"], "200.0")
            self.assertEqual(async_rank[0]["prefetch_ssd_ms"], "4.0")
            self.assertEqual(async_rank[0]["prefetch_cpu_ms"], "1.0")
            self.assertEqual(async_rank[0]["gpu_d2h_ms"], "3.0")

            async_global = _read_rows(
                Path(directory) / "metrics_async_iteration_global.tsv"
            )
            self.assertEqual(async_global[0]["ssd_future_read_bytes"], "500.0")
            self.assertEqual(async_global[0]["prefetch_ssd_ms_max"], "6.0")
            self.assertEqual(async_global[0]["prefetch_ssd_ms_mean"], "5.0")
            self.assertEqual(async_global[0]["gpu_d2h_bytes"], "250.0")
            self.assertEqual(async_global[0]["gpu_d2h_ms_max"], "3.0")
            self.assertEqual(async_global[0]["gpu_d2h_ms_mean"], "2.5")

    def test_missing_required_attribution_fails_fast(self):
        with tempfile.TemporaryDirectory() as directory:
            writer = DistributedMetricsWriter(
                args=SimpleNamespace(
                    log_folder=directory,
                    tide_detailed_metrics=True,
                ),
                context=_Context(),
            )
            with self.assertRaisesRegex(ValueError, "target_iteration"):
                writer.write_io_events(
                    [
                        {
                            "operation": "ssd_read_future",
                            "tier": "ssd",
                            "origin_iteration": 1,
                            "target_iteration": None,
                            "blocks": 1,
                            "bytes": 100,
                            "service_ms": 2.0,
                        }
                    ]
                )

    def test_compaction_metrics_write_rank_and_global_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            writer = DistributedMetricsWriter(
                args=SimpleNamespace(
                    log_folder=directory,
                    tide_detailed_metrics=True,
                ),
                context=_Context(),
            )
            writer.write_compaction(
                {
                    "trigger": "periodic",
                    "iteration": 5000,
                    "rounds": 2,
                    "before_patches": 12,
                    "after_patches": 8,
                    "input_bytes": 200,
                    "output_bytes": 120,
                    "reclaimed_bytes": 80,
                    "duration_ms": 6.0,
                    "actual_concurrency": 2,
                }
            )

            rank_row = _read_rows(
                Path(directory) / "metrics_compaction_rank0.tsv"
            )[0]
            self.assertEqual(rank_row["trigger"], "periodic")
            self.assertEqual(rank_row["iteration"], "5000")
            self.assertEqual(rank_row["output_bytes"], "120")

            global_row = _read_rows(
                Path(directory) / "metrics_compaction_global.tsv"
            )[0]
            self.assertEqual(global_row["rounds"], "5")
            self.assertEqual(global_row["input_bytes"], "500")
            self.assertEqual(global_row["output_bytes"], "320")
            self.assertEqual(global_row["duration_ms_max"], "8.0")
            self.assertEqual(global_row["duration_ms_mean"], "7.0")


if __name__ == "__main__":
    unittest.main()
