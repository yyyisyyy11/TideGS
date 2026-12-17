"""Run storage unittest modules on CPU without unsupported CUDA NVTX markers.

Usage: python -m tools.run_storage_cpu_tests tests.test_inplace_storage
All arguments are forwarded to unittest. Storage and tensor operations are real.
"""
from contextlib import ExitStack
import unittest
from unittest.mock import patch

import torch


def main():
    with ExitStack() as stack:
        if not torch.cuda.is_available():
            print(
                "CPU validation: disabled only NVTX range_push/range_pop; "
                "storage and tensor operations are unchanged.",
                flush=True,
            )
            stack.enter_context(patch.object(torch.cuda.nvtx, "range_push", return_value=None))
            stack.enter_context(patch.object(torch.cuda.nvtx, "range_pop", return_value=None))
        else:
            print("CUDA available: NVTX markers remain enabled.", flush=True)
        unittest.main(module=None)


if __name__ == "__main__":
    main()
