"""Small, explicit distributed runtime wrapper for TideGS training."""

from __future__ import annotations

import os
import math
import json
import time
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any, List, Sequence

import torch
import torch.distributed as dist
from utils.tide_trace import tide_range
from utils.distributed_error_control import MicroPipelineErrorController
from utils.pipeline_mode import normalize_pipeline_mode


_DISTRIBUTED_MODES = {"off", "gaussian_sharded"}


def _positive_timeout(name: str, default: str) -> float:
    legacy_name = name.replace("TIDE_MICRO_PIPELINE_", "TIDE_PC1_", 1)
    value = float(os.environ.get(name, os.environ.get(legacy_name, default)))
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return value


def distributed_mode(args: Any) -> str:
    return str(getattr(args, "tide_distributed_mode", "off")).lower()


def distributed_requested(args: Any) -> bool:
    return distributed_mode(args) != "off"


@dataclass(frozen=True)
class DistributedContext:
    mode: str = "off"
    rank: int = 0
    local_rank: int = 0
    world_size: int = 1
    error_group: Any = field(default=None, repr=False, compare=False)
    micro_pipeline_error_controller: Any = field(default=None, repr=False, compare=False)
    pipeline_comm_worker: Any = field(default=None, repr=False, compare=False)
    micro_pipeline_native_runtime: Any = field(default=None, repr=False, compare=False)
    # The plan-control group is deliberately separate from NCCL.  It carries
    # only small CPU Python payloads, so predictive planning can publish while
    # the training process group is executing NCCL collectives.
    plan_group: Any = field(default=None, repr=False, compare=False)
    # Main-thread batch contracts must not interleave collectives with the
    # asynchronous planner on plan_group, even though both use CPU metadata.
    contract_group: Any = field(default=None, repr=False, compare=False)

    @property
    def enabled(self) -> bool:
        return self.mode != "off"

    @property
    def is_rank0(self) -> bool:
        return self.rank == 0

    @classmethod
    def initialize(cls, args: Any) -> "DistributedContext":
        pipeline_mode = normalize_pipeline_mode(getattr(args, "tide_forward_pipeline", "off"))
        args.tide_forward_pipeline = pipeline_mode
        mode = distributed_mode(args)
        if mode not in _DISTRIBUTED_MODES:
            raise ValueError(
                f"Invalid tide_distributed_mode={mode!r}; expected one of "
                f"{sorted(_DISTRIBUTED_MODES)}"
            )
        if mode == "off":
            if int(os.environ.get("WORLD_SIZE", "1")) > 1:
                raise RuntimeError(
                    "torchrun detected but tide_distributed_mode=off; enable "
                    "gaussian_sharded mode or launch a single process"
                )
            return cls()

        missing = [name for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE") if name not in os.environ]
        if missing:
            raise RuntimeError(
                "Distributed TideGS must be launched with torchrun; missing environment "
                f"variables: {', '.join(missing)}"
            )

        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        if world_size <= 1:
            raise RuntimeError("gaussian_sharded mode requires WORLD_SIZE > 1")
        if not torch.cuda.is_available():
            raise RuntimeError("gaussian_sharded mode requires CUDA")

        torch.cuda.set_device(local_rank)
        # Use one timeout for both the NCCL training group and the CPU plan
        # group.  A long SSD maintenance burst may legitimately exceed the
        # usual ten-minute default.
        pg_timeout = timedelta(
            seconds=int(os.environ.get("TIDE_PG_TIMEOUT_SEC", 3600))
        )
        if not dist.is_initialized():
            # NCCL's built-in collective timeout is 10 minutes, and a compaction burst can
            # legitimately exceed it: the compaction barrier is an all-gather that the other
            # ranks wait on while one rank streams tens of GiB to the SSD.  On 2026-09-25 that
            # aborted a 200K run at iteration ~70k with
            # "Watchdog caught collective operation timeout: ... OpType=ALLGATHER ...
            #  Timeout(ms)=600000".  Raise it so a long maintenance burst cannot kill the job;
            # TIDE_PG_TIMEOUT_SEC overrides without another code edit.
            dist.init_process_group(
                backend="nccl", init_method="env://", timeout=pg_timeout
            )
        if dist.get_rank() != rank or dist.get_world_size() != world_size:
            raise RuntimeError(
                "torch.distributed process-group metadata does not match torchrun"
            )

        micro = pipeline_mode == "micro"
        # Gloo error checkpoints alone cannot interrupt a main thread blocked
        # in CUDA/NCCL. Micro Pipeline additionally needs independent fatal supervision.
        if micro:
            setup_timeout = timedelta(seconds=_positive_timeout("TIDE_MICRO_PIPELINE_ERROR_TIMEOUT_SEC", "30"))
            io_timeout = timedelta(seconds=_positive_timeout("TIDE_MICRO_PIPELINE_CONTROL_IO_TIMEOUT_SEC", "1"))
            stage_timeout = _positive_timeout("TIDE_MICRO_PIPELINE_STAGE_TIMEOUT_SEC", "60")
            # A healthy peer can still be completing a protected host stage
            # when another rank reaches its CPU checkpoint. Gloo must not
            # time out earlier than the controller's permitted stage skew.
            runtime_timeout = max(setup_timeout, timedelta(
                seconds=stage_timeout + 2 * io_timeout.total_seconds() + 5,
            ))
            error_group = dist.new_group(
                backend="gloo", timeout=runtime_timeout,
            )
        else:
            error_group = dist.new_group(backend="gloo")
        micro_pipeline_error_controller = None
        if micro:
            control_store = None
            control_port = [None]
            if rank == 0:
                control_store = dist.TCPStore(
                    host_name="0.0.0.0", port=0, world_size=world_size,
                    is_master=True, timeout=setup_timeout, wait_for_workers=False,
                )
                control_port[0] = control_store.port
            # This CPU startup exchange allocates a unique port per job. The
            # watchdog never runs collectives on this (or the NCCL) group.
            dist.broadcast_object_list(control_port, src=0, group=error_group)
            if rank != 0:
                control_store = dist.TCPStore(
                    host_name=os.environ["MASTER_ADDR"], port=int(control_port[0]),
                    world_size=world_size, is_master=False,
                    timeout=setup_timeout, wait_for_workers=False,
                )
            control_store.set_timeout(io_timeout)
            micro_pipeline_error_controller = MicroPipelineErrorController(
                store=control_store, rank=rank, world_size=world_size,
                stage_timeout=stage_timeout,
            )

        args.gpu = local_rank
        plan_group = dist.new_group(
            ranks=list(range(world_size)),
            backend="gloo",
            timeout=pg_timeout,
        )
        contract_group = dist.new_group(
            ranks=list(range(world_size)),
            backend="gloo",
            timeout=pg_timeout,
        )
        context = cls(
            mode=mode,
            rank=rank,
            local_rank=local_rank,
            world_size=world_size,
            error_group=error_group,
            micro_pipeline_error_controller=micro_pipeline_error_controller,
            plan_group=plan_group,
            contract_group=contract_group,
        )
        setattr(args, "_tide_distributed_context", context)
        return context

    def barrier(self) -> None:
        if self.enabled:
            with tide_range("tide.sync.barrier"):
                dist.barrier()

    def broadcast_object(self, value: Any, src: int = 0) -> Any:
        if not self.enabled:
            return value
        payload = [value if self.rank == src else None]
        with tide_range("tide.comm.object_collective"):
            dist.broadcast_object_list(payload, src=src, device=torch.device("cuda", self.local_rank))
        return payload[0]

    def broadcast_plan_object(
        self,
        value: Any,
        src: int = 0,
        group: Any = None,
    ) -> Any:
        """Broadcast a CPU-only plan payload through the independent Gloo group."""

        if not self.enabled:
            return value
        plan_group = self.plan_group if group is None else group
        if plan_group is None:
            raise RuntimeError("Distributed plan group is not initialized")
        payload = [value if self.rank == src else None]
        with tide_range("tide.comm.plan_publish"):
            dist.broadcast_object_list(
                payload,
                src=src,
                group=plan_group,
                device=torch.device("cpu"),
            )
        return payload[0]

    def all_gather_plan_object(self, value: Any) -> List[Any]:
        """Gather small CPU plan-worker statuses through the Gloo group."""

        if not self.enabled:
            return [value]
        if self.plan_group is None:
            raise RuntimeError("Distributed plan group is not initialized")
        gathered: List[Any] = [None for _ in range(self.world_size)]
        with tide_range("tide.comm.plan_status"):
            dist.all_gather_object(gathered, value, group=self.plan_group)
        return gathered

    def all_gather_plan_int64(self, values: Sequence[int]) -> List[List[int]]:
        """Gather fixed-size CPU metadata without touching CUDA streams."""

        if not self.enabled or self.world_size <= 1:
            return [list(int(v) for v in values)]
        if self.contract_group is None:
            raise RuntimeError("Distributed contract group is not initialized")
        local = torch.tensor(list(values), dtype=torch.int64, device="cpu")
        if hasattr(dist, "all_gather_into_tensor"):
            gathered = torch.empty(
                self.world_size * local.numel(), dtype=torch.int64, device="cpu"
            )
            dist.all_gather_into_tensor(gathered, local, group=self.contract_group)
            return gathered.reshape(self.world_size, local.numel()).tolist()
        gathered = [torch.empty_like(local) for _ in range(self.world_size)]
        dist.all_gather(gathered, local, group=self.contract_group)
        return [row.tolist() for row in gathered]

    def gather_phase_status(self, payload: dict, *, group=None) -> List[dict]:
        """Exchange CPU failure flags first. Only failures need error strings."""
        if not self.enabled or self.world_size <= 1:
            return [payload]
        control = self.contract_group if group is None else group
        if control is None:
            raise RuntimeError("Distributed status group is not initialized")
        failed = int(payload["error"] is not None)
        with tide_range("tide.comm.phase_status"):
            if "rows" in payload:
                # Resident and bounds counts are main-thread contracts.
                if group is not None:
                    raise ValueError("Row counts require the main-thread contract group")
                rows = self.all_gather_plan_int64([failed, payload["rows"]])
                if not any(row[0] for row in rows):
                    return [{"error": None, "rows": row[1]} for row in rows]
            else:
                flag = torch.tensor([failed], dtype=torch.int32, device="cpu")
                dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=control)
                if not flag.item():
                    return []
        return self.all_gather_object(payload, group=control)

    def gather_loss_records(self, payload: dict) -> List[dict]:
        """Keep complete per-rank logs with one CPU exchange for small payloads."""
        if not self.enabled or self.world_size <= 1:
            return [payload]
        if self.contract_group is None:
            raise RuntimeError("Distributed contract group is not initialized")
        if not hasattr(dist, "all_gather_into_tensor"):
            return self.all_gather_object(payload, group=self.contract_group)

        import pickle
        import numpy as np

        # Same trusted peers as all_gather_object. A zero header requests the
        # full object path on every rank, including peers with short records.
        packet = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)
        local = np.zeros(4096, dtype=np.uint8)
        if len(packet) <= len(local) - 4:
            local[:4].view(np.uint32)[0] = len(packet)
            local[4:4 + len(packet)] = np.frombuffer(packet, dtype=np.uint8)
        gathered = torch.empty((self.world_size, len(local)), dtype=torch.uint8, device="cpu")
        dist.all_gather_into_tensor(gathered.view(-1), torch.from_numpy(local), group=self.contract_group)
        records = gathered.numpy()
        sizes = records[:, :4].view(np.uint32).reshape(-1).tolist()
        if not all(sizes):
            return self.all_gather_object(payload, group=self.contract_group)
        return [pickle.loads(row[4:4 + size]) for row, size in zip(records, sizes)]

    def gather_packed_rows_to_rank0(self, rows: torch.Tensor, sizes: Sequence[int]) -> torch.Tensor:
        """Return rank-ordered CPU records on rank 0, and local records elsewhere."""
        if not self.enabled or self.world_size <= 1:
            return rows
        if self.contract_group is None:
            raise RuntimeError("Distributed contract group is not initialized")
        if not any(sizes[1:]):
            return rows
        # Gloo gather requires equal sizes. Variable splits send only valid
        # records to the visibility/checkpoint owner, including for empty ranks.
        receive = list(sizes) if self.is_rank0 else [0] * self.world_size
        result = rows.new_empty((sum(receive), rows.size(1)))
        dist.all_to_all_single(
            result, rows,
            output_split_sizes=receive,
            input_split_sizes=[rows.size(0)] + [0] * (self.world_size - 1),
            group=self.contract_group,
        )
        return result if self.is_rank0 else rows

    def all_gather_object(self, value: Any, *, group=None) -> List[Any]:
        if not self.enabled:
            return [value]
        gathered: List[Any] = [None for _ in range(self.world_size)]
        with tide_range("tide.comm.object_collective"):
            dist.all_gather_object(gathered, value, group=group)
        return gathered

    def ensure_pipeline_comm_worker(
        self, *, buffer_count: int = 2, comm_stream=None,
        require_tile_mask: bool = False,
    ):
        """Load native capabilities on the owner thread, then reuse one worker.

        The frozen context owns the runtime for its entire rank lifetime; batch
        pipelines borrow it and must not shut it down between batches.
        """
        if not self.enabled or self.micro_pipeline_error_controller is None:
            raise RuntimeError("Micro Pipeline communication requires an initialized error controller")
        buffer_count = int(buffer_count)
        if buffer_count < 2:
            raise ValueError("Micro Pipeline buffer_count must be at least 2")
        worker = self.pipeline_comm_worker
        if worker is not None:
            if worker.buffer_count != buffer_count:
                raise RuntimeError("Micro Pipeline buffer_count cannot change during a rank lifetime")
            return worker

        from utils.micro_pipeline_native_capabilities import check_micro_pipeline_native_capabilities
        from gsplat.distributed_pipeline import PipelineCommWorker

        # Loading/JIT compilation here is intentional: the communication thread
        # must never be the first caller of a CUDA extension.
        with self.micro_pipeline_error_controller.operation("Micro Pipeline native initialization and worker startup"):
            runtime = check_micro_pipeline_native_capabilities(require_tile_mask=require_tile_mask)
            # C1 wire width must be identical on all peers, including when one
            # node still has a legacy extension. Negotiate just once per worker.
            local_rows = runtime.get("gsplat", {}).get("packed_row_intersections", False)
            runtime["c1_camera_ids_only"] = all(
                row == [1] for row in self.all_gather_plan_int64([int(local_rows)])
            )
            print(
                f"[Micro Pipeline native rank={self.rank}] " + json.dumps(runtime, sort_keys=True),
                flush=True,
            )
            worker = PipelineCommWorker(
                device=torch.device("cuda", self.local_rank),
                comm_stream=comm_stream,
                buffer_count=buffer_count,
                default_timeout_s=self.micro_pipeline_error_controller.stage_timeout,
                on_failure=lambda error: self.micro_pipeline_error_controller.fail(
                    "Micro Pipeline communication worker", error,
                ),
            )
        object.__setattr__(self, "micro_pipeline_native_runtime", runtime)
        object.__setattr__(self, "pipeline_comm_worker", worker)
        return worker

    def close(self) -> None:
        worker = self.pipeline_comm_worker
        if worker is not None:
            controller = self.micro_pipeline_error_controller
            deadline = time.monotonic() + controller.stage_timeout
            # Keep fatal supervision alive while queue, GPU events and worker
            # shutdown are still capable of blocking.
            with controller.operation("Micro Pipeline communication worker shutdown"):
                worker.drain(deadline)
                worker.close(deadline)
        if self.enabled and dist.is_initialized():
            if self.micro_pipeline_error_controller is not None:
                self.micro_pipeline_error_controller.close()
                # Rank 0 owns the TCPStore server. All watchdogs must stop
                # before that server is released during healthy shutdown.
                dist.barrier(group=self.error_group)
                self.micro_pipeline_error_controller.release_store()
            if self.error_group is not None:
                dist.destroy_process_group(self.error_group)
            if self.plan_group is not None:
                dist.destroy_process_group(self.plan_group)
            if self.contract_group is not None:
                dist.destroy_process_group(self.contract_group)
            dist.destroy_process_group()


def get_distributed_context(args: Any) -> DistributedContext:
    context = getattr(args, "_tide_distributed_context", None)
    return context if context is not None else DistributedContext()
