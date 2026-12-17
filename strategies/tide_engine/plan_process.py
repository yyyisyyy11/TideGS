"""One CPU preview at a time. Only the training process commits planner state."""
import multiprocessing
import pickle
import threading
import time
from dataclasses import dataclass, replace

import numpy as np

from .distributed_plan import DistributedBatchPlanner


@dataclass
class ResidentPreview:
    iteration: int
    rank_resident_blocks: list


def _serve(pipe, config):
    try:
        planner = DistributedBatchPlanner(**config)
        pipe.send(("ready", None))
        while True:
            request = pipe.recv()
            if request is None:
                break
            key, state, camera_ids, offsets, block_ids = request
            iteration, epoch, generation = key
            start = time.monotonic_ns()
            planner.restore_state(state)
            blocks = {cam: block_ids[offsets[i]:offsets[i+1]].tolist()
                      for i, cam in enumerate(camera_ids)}
            plan, predicted = planner.preview(iteration=iteration, epoch=epoch,
                                             camera_ids=camera_ids, camera_blocks=blocks,
                                             share_residency=True)
            computed = time.monotonic_ns()
            # Only rank zero receives the private plan and planner state.
            if planner.is_topc:
                # Pipe.send serializes these together and preserves shared residency.
                private = (plan, predicted)
                residents = plan.topc_residency()
            else:
                private = pickle.dumps((plan, predicted), protocol=5)
                residents = ResidentPreview(iteration, [
                    np.asarray(ids, dtype=np.int64) for ids in plan.rank_resident_blocks
                ])
            packed = time.monotonic_ns()
            pipe.send(("result", (key, private, residents, start, computed, packed)))
    except (EOFError, BrokenPipeError):
        pass
    except BaseException as exc:
        pipe.send(("error", f"{type(exc).__name__}: {exc}"))
    finally:
        pipe.close()


class PlanProcess:
    def __init__(self, planner, timeout=60.0):
        config = dict(
            block_owner=planner.block_owner, total_points=planner.total_points,
            block_size=planner.block_size, world_size=planner.world_size,
            resident_capacity_blocks=planner.capacity, resident_lambda=planner.resident_lambda,
            resident_recency_decay=planner.recency_decay,
            balanced_seed_fraction=planner.balanced_seed_fraction,
            camera_assignment=planner.camera_assignment,
            resident_selection_policy=planner.resident_selection_policy,
        )
        self.timeout = timeout
        self._busy = threading.Lock()
        ctx = multiprocessing.get_context("spawn")
        self._pipe, child = ctx.Pipe()
        self._process = ctx.Process(target=_serve, args=(child, config),
                                    name="tide-cpu-planner", daemon=True)
        try:
            self._process.start()
            child.close()
            self._receive("ready")
        except BaseException:
            child.close()
            self.close()
            raise

    def _receive(self, expected):
        if not self._pipe.poll(self.timeout):
            raise TimeoutError(f"CPU planner timeout waiting for {expected}")
        kind, body = self._pipe.recv()
        if kind != expected:
            raise RuntimeError(f"CPU planner failed ({kind}): {body}")
        return body

    def preview(self, planner, iteration, epoch, camera_ids, snapshot):
        if not self._busy.acquire(blocking=False):
            raise RuntimeError("CPU planner already has a pending preview")
        try:
            start = time.monotonic_ns()
            key = (int(iteration), int(epoch), snapshot["bounds_generation"])
            source = snapshot["union_camera_blocks"]
            parts = [np.asarray(source[cam], dtype=np.int64) for cam in camera_ids]
            offsets = np.cumsum([0] + [len(p) for p in parts])
            request = (key, planner.snapshot_state(), list(camera_ids), offsets, np.concatenate(parts))
            message = pickle.dumps(request, protocol=5)
            sent = time.monotonic_ns()
            # poll alone cannot time out a blocked write or a partial large frame.
            expired = threading.Event()

            def expire():
                expired.set()
                if self._process.is_alive():
                    self._process.kill()

            deadline = threading.Timer(self.timeout, expire)
            deadline.daemon = True
            deadline.start()
            try:
                self._pipe.send_bytes(message)
                token, private, residents, began, computed, packed = self._receive("result")
            except TimeoutError:
                expire()
                raise
            except (OSError, EOFError) as exc:
                if expired.is_set():
                    raise TimeoutError(f"CPU planner timed out at iteration {iteration}") from exc
                raise
            finally:
                deadline.cancel()
                deadline.join()
            received = time.monotonic_ns()
            if token != key or len(residents.rank_resident_blocks) != planner.world_size:
                raise RuntimeError("Stale or incomplete CPU preview")
            timings = {
                "bg_plan_request_pack_ms": (sent-start)/1e6,
                "bg_plan_result_pack_ms": (packed-computed)/1e6,
                "bg_plan_result_transfer_ms": (received-packed)/1e6,
                "plan_cpu_background_ms": (computed-began)/1e6,
            }
            return private, residents, timings
        except TimeoutError:
            raise
        except (OSError, EOFError) as exc:
            raise RuntimeError(f"CPU planner pipe failed at iteration {iteration}") from exc
        finally:
            self._busy.release()

    def close(self):
        if not self._pipe.closed:
            try:
                if self._process.is_alive() and not self._busy.locked():
                    self._pipe.send(None)
            except (OSError, EOFError):
                pass
            finally:
                self._pipe.close()
        if self._process.pid is not None:
            self._process.join(2)
            if self._process.is_alive():
                self._process.terminate()
                self._process.join(2)
            if self._process.is_alive():
                self._process.kill()
                self._process.join()


def unpack_preview(preview, iteration, camera_ids):
    private = preview["private"]
    plan, state = pickle.loads(private) if isinstance(private, bytes) else private
    if plan.iteration != iteration or plan.global_camera_ids != list(camera_ids):
        raise RuntimeError("CPU planner returned mismatched cameras or iteration")
    return replace(plan, plan_ms=preview["cpu_ms"], block_cull_ms=preview["snapshot_ms"],
                   **preview["cull_metrics"]), state
