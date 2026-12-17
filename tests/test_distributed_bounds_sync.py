import ast
from contextlib import contextmanager, nullcontext
from unittest.mock import patch
from pathlib import Path
from typing import Optional, Sequence
import time
import unittest
from datetime import timedelta
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import numpy as np
import torch
import torch.distributed as dist
from utils.distributed import DistributedContext
from strategies.tide_engine.phase_clock import PhaseClock, phase, timed_phase


ENGINE_PATH = (
    Path(__file__).resolve().parents[1]
    / "strategies"
    / "tide_engine"
    / "distributed_engine.py"
)


def _function_node(name):
    tree = ast.parse(ENGINE_PATH.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"Missing function {name}")


def _load_sync_bounds():
    nodes = [
        _function_node("_error_description"),
        _function_node("_synchronize_rank_errors"),
        _function_node("_sync_bounds"),
    ]
    module = ast.Module(body=nodes, type_ignores=[])
    ast.fix_missing_locations(module)
    ranges = []

    @contextmanager
    def tide_range(name):
        ranges.append(("begin", name))
        try:
            yield
        finally:
            ranges.append(("end", name))

    namespace = {
        "DistributedContext": object,
        "Optional": Optional,
        "Sequence": Sequence,
        "np": np,
        "torch": torch,
        "tide_range": tide_range,
        "phase": phase,
        "timed_phase": timed_phase,
        "time": time,
    }
    exec(compile(module, str(ENGINE_PATH), "exec"), namespace)
    sync_bounds = namespace["_sync_bounds"]
    sync_bounds.test_ranges = ranges
    return sync_bounds


class _PendingBounds:
    def wait(self):
        return [7], [[0.0, 0.0, 0.0, 1.0, 1.0, 1.0]]


class _Manager:
    def stage_block_bounds(self, block_ids):
        if block_ids != [7]:
            raise AssertionError(f"unexpected updated blocks: {block_ids}")
        return _PendingBounds()


class _ScriptedContext:
    world_size = 2

    def __init__(self, rank, *, application_failure=True):
        self.rank = rank
        self.application_failure = application_failure
        self.gathered = []

    def all_gather_object(self, value):
        self.gathered.append(value)
        call = len(self.gathered)
        if call == 1:
            return [
                {"rank": 0, "error": None, "rows": 1},
                {"rank": 1, "error": None, "rows": 0},
            ]
        if call == 3:
            rank0_error = (
                "OSError: rank 0 bounds apply failed"
                if self.application_failure
                else None
            )
            return [
                {"rank": 0, "error": rank0_error},
                {"rank": 1, "error": None},
            ]
        raise AssertionError(f"unexpected all_gather_object call {call}")

    def gather_packed_rows_to_rank0(self, value, sizes):
        if sizes != [1, 0] or value.dtype != torch.uint8 or value.shape != (1, 32):
            raise AssertionError("bad bounds packet")
        self.gathered.append(value)
        return value


class _Adapter:
    def __init__(self, *, fail=False):
        self.fail = fail
        self.updates = []

    def update_block_bounds(self, block_ids, bounds):
        self.updates.append((list(block_ids), bounds.tolist()))
        if self.fail:
            raise OSError("rank 0 bounds apply failed")


@patch("utils.distributed.tide_range", new=lambda *args: nullcontext())
def _bounds_rank(rank, store):
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2,
                            timeout=timedelta(seconds=20))
    try:
        context = DistributedContext(mode="gaussian_sharded", rank=rank, world_size=2,
                                     contract_group=dist.group.WORLD)
        # Healthy phases never pickle metadata. Both ranks must enter the same
        # detail collective if just one rank reports an error.
        payload = {"rank": rank, "error": None}
        with patch.object(dist, "all_gather_object", side_effect=AssertionError("object gather")):
            assert context.gather_phase_status(payload) == []
            assert context.gather_phase_status(payload, group=dist.group.WORLD) == []
            rows = context.gather_phase_status(dict(payload, rows=rank * 2**34))
            assert [r["rows"] for r in rows] == [0, 2**34]
        for has_count in (True, False):
            failed = dict(payload, error="OSError: injected" if rank == 1 else None)
            if has_count:
                failed["rows"] = 0
            details = context.gather_phase_status(failed)
            assert [r["error"] for r in details] == [None, "OSError: injected"]
        sync = _load_sync_bounds()
        for counts in ((0, 0), (1, 0), (0, 2), (2, 1), (2, 2)):
            ids = [[2**34 + 10 * r + j for j in range(count)] for r, count in enumerate(counts)]
            values = [torch.arange(count * 6, dtype=torch.float32).view(count, 6) + r * 100
                      for r, count in enumerate(counts)]
            pending = SimpleNamespace(wait=lambda: (ids[rank], values[rank]))
            manager = SimpleNamespace(stage_block_bounds=lambda blocks: pending if blocks else None)
            adapter = _Adapter()
            sync(context=context, storage_adapter=adapter, manager=manager, updated_blocks=ids[rank])
            if rank == 0:
                expected = [(ids[0] + ids[1], torch.cat(values).tolist())] if sum(counts) else []
            else:
                expected = [(ids[rank], values[rank].tolist())] if counts[rank] else []
            if adapter.updates != expected:
                raise AssertionError((counts, adapter.updates, expected))
        try:
            sync(context=context, storage_adapter=_Adapter(fail=rank == 0),
                 manager=manager, updated_blocks=ids[rank])
        except RuntimeError as exc:
            assert "rank=0 OSError: rank 0 bounds apply failed" in str(exc)
            assert isinstance(exc.__cause__, OSError) == (rank == 0)
        else:
            raise AssertionError("peer missed bounds failure")
    finally:
        dist.destroy_process_group()


class DistributedBoundsSyncTest(unittest.TestCase):
    @unittest.skipUnless(dist.is_available() and dist.is_gloo_available(), "Gloo unavailable")
    def test_variable_sized_bounds_only_gathered_on_rank0(self):
        with TemporaryDirectory() as tmp:
            torch.multiprocessing.spawn(_bounds_rank, args=((Path(tmp) / "store").as_uri(),), nprocs=2)

    def test_apply_failure_is_synchronized_on_failing_and_peer_ranks(self):
        sync_bounds = _load_sync_bounds()

        for rank in (0, 1):
            with self.subTest(rank=rank):
                context = _ScriptedContext(rank)
                adapter = _Adapter(fail=rank == 0)
                with self.assertRaisesRegex(
                    RuntimeError,
                    "Distributed TideGS bounds application failed: "
                    "rank=0 OSError: rank 0 bounds apply failed",
                ) as raised:
                    sync_bounds(
                        context=context,
                        storage_adapter=adapter,
                        manager=_Manager(),
                        updated_blocks=[7],
                    )

                self.assertEqual(len(context.gathered), 3)
                self.assertEqual(len(adapter.updates), 1)
                self.assertEqual(
                    [name for action, name in sync_bounds.test_ranges if action == "begin"],
                    [name for action, name in sync_bounds.test_ranges if action == "end"],
                )
                if rank == 0:
                    self.assertIsInstance(raised.exception.__cause__, OSError)
                    self.assertEqual(
                        context.gathered[2]["error"],
                        "OSError: rank 0 bounds apply failed",
                    )
                else:
                    self.assertIsNone(raised.exception.__cause__)
                    self.assertIsNone(context.gathered[2]["error"])

    def test_successful_apply_still_participates_in_error_sync(self):
        sync_bounds = _load_sync_bounds()
        context = _ScriptedContext(rank=0, application_failure=False)
        adapter = _Adapter()

        with PhaseClock() as clock:
            sync_bounds(
                context=context,
                storage_adapter=adapter,
                manager=_Manager(),
                updated_blocks=[7],
            )
        timings = clock.finish()
        self.assertGreater(timings["wall_bounds_retention_ms"], 0)
        self.assertGreater(timings["wall_rank_sync_ms"], 0)

        self.assertEqual(len(context.gathered), 3)
        self.assertEqual(
            [name for action, name in sync_bounds.test_ranges if action == "begin"],
            [name for action, name in sync_bounds.test_ranges if action == "end"],
        )
        self.assertEqual(context.gathered[2], {"rank": 0, "error": None})
        self.assertEqual(
            adapter.updates,
            [([7], [[0.0, 0.0, 0.0, 1.0, 1.0, 1.0]])],
        )


if __name__ == "__main__":
    unittest.main()
