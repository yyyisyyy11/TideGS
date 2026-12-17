"""Loss log transport and camera schedule checks using real CPU collectives."""

import ast
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.distributed as dist

from utils.distributed import DistributedContext


def order_records():
    path = Path(__file__).parents[1] / "train_tidegs.py"
    fn = next(n for n in ast.parse(path.read_text()).body
              if isinstance(n, ast.FunctionDef) and n.name == "_order_distributed_losses")
    ns = {"np": np}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), ns)
    return ns[fn.name]


def check_transport(rank, store):
    dist.init_process_group("gloo", init_method=store, rank=rank, world_size=2,
                            timeout=timedelta(seconds=20))
    try:
        ctx = DistributedContext(mode="gaussian_sharded", rank=rank, world_size=2,
                                 contract_group=dist.group.WORLD)
        order = order_records()
        for long_name in (False, True, False):
            names = ["camera_0", "场景" * (3000 if long_name else 1)]
            logs = [dict(records=[(2**35 + i, 0.1 + i, names[i])], sparsity=i / 3)
                    for i in range(2)]
            with patch("utils.distributed.tide_range", return_value=nullcontext()), \
                    patch.object(dist, "all_gather_object", wraps=dist.all_gather_object) as objects:
                actual = ctx.gather_loss_records(logs[rank])
                assert objects.call_count == int(long_name)
            assert actual == logs
            losses, filenames, densities = order(actual, [2**35 + 1, 2**35])
            np.testing.assert_array_equal(losses, np.array([1.1, 0.1], dtype=np.float32))
            assert filenames == names[::-1]
            assert densities == [0., 1. / 3]
    finally:
        dist.destroy_process_group()


class LossRecordTest(unittest.TestCase):
    @unittest.skipUnless(dist.is_available() and dist.is_gloo_available(), "requires Gloo")
    def test_complete_logs_and_collective_fallback_on_one_long_record(self):
        with TemporaryDirectory() as tmp:
            torch.multiprocessing.spawn(check_transport, args=((Path(tmp) / "store").as_uri(),), nprocs=2)

    def test_invalid_records_are_not_silently_reordered(self):
        order = order_records()
        for ids, expected in (([1], "count mismatch"), ([1, 1], "duplicate"), ([1, 3], "missing camera 2")):
            with self.subTest(ids=ids), self.assertRaisesRegex(RuntimeError, expected):
                order([dict(records=[(i, 0., "image") for i in ids], sparsity=1.)], [1, 2])
