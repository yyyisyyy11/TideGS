"""Real CPU-thread/Future/deadline behavior, with no torch dependency."""

import importlib.util
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
import unittest


_PATH = Path(__file__).resolve().parents[1] / 'submodules/gsplat/gsplat/_pipeline_worker.py'
_SPEC = importlib.util.spec_from_file_location('micro_pipeline_worker_behavior', _PATH)
worker_module = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = worker_module
_SPEC.loader.exec_module(worker_module)


class DeviceEvent:
    def __init__(self, ready=True):
        self.ready = threading.Event()
        if ready:
            self.ready.set()

    def query(self):
        return self.ready.is_set()


def request(index, stage='C1', timeout=2, slot=None):
    return SimpleNamespace(
        identity=worker_module.CommunicationIdentity(0, 3, index,
            index % 2 if slot is None else slot, stage, index),
        deadline=worker_module.deadline_after(timeout))


class CommWorkerBehaviorTest(unittest.TestCase):
    def test_nonfinite_timeout_or_deadline_is_rejected(self):
        for value in (float('nan'), float('inf'), -1, 0):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, 'finite|positive'):
                    worker_module.FIFOCommWorker(
                        execute=lambda stage, task: None, default_timeout_s=value)
        for value in (float('nan'), float('inf')):
            with self.assertRaisesRegex(ValueError, 'finite'):
                worker_module.remaining(value, 'test')

    def worker(self, execute, **kwargs):
        worker = worker_module.FIFOCommWorker(execute=execute, **kwargs)
        self.addCleanup(self.cleanup, worker)
        return worker

    @staticmethod
    def cleanup(worker):
        if worker._aborted is None and not worker._closed:
            worker.close(worker_module.deadline_after(2))
        elif not worker._closed:
            worker.thread.join(timeout=0.2)

    def test_single_daemon_fifo_preserves_window_collective_order(self):
        order, threads, initialized = [], [], []

        def execute(stage, task):
            time.sleep(0.003 if task.identity.microbatch_index == 0 else 0.001)
            order.append((stage, task.identity.microbatch_index))
            threads.append(threading.get_native_id())
            return SimpleNamespace(done_event=DeviceEvent())

        worker = self.worker(execute, initialize=lambda: initialized.append(
            threading.get_native_id()), buffer_count=2)
        futures = [worker.enqueue_c1(request(0)), worker.enqueue_c1(request(1)),
                   worker.enqueue_c2(request(0, 'C2')), worker.enqueue_c2(request(1, 'C2'))]
        for future in futures:
            worker_module.wait_future(future, worker_module.deadline_after(2))
        worker.drain(worker_module.deadline_after(2))
        self.assertEqual(order, [('C1', 0), ('C1', 1), ('C2', 0), ('C2', 1)])
        self.assertEqual(len(set(threads)), 1)
        self.assertEqual(threads[0], initialized[0])
        self.assertNotEqual(threads[0], threading.get_native_id())
        self.assertTrue(worker.thread.daemon)
        self.assertEqual(worker._queue.maxsize, 4)
        self.assertEqual(len(initialized), 1)

    def test_future_publication_does_not_claim_gpu_completion(self):
        event = DeviceEvent(False)
        worker = self.worker(lambda stage, task: SimpleNamespace(done_event=event))
        result = worker_module.wait_future(worker.enqueue_c1(request(0)),
                                          worker_module.deadline_after(2))
        self.assertFalse(result.done_event.query())
        timer = threading.Timer(0.03, event.ready.set)
        timer.start()
        self.addCleanup(timer.join)
        start = time.monotonic()
        worker.drain(worker_module.deadline_after(2))
        self.assertGreater(time.monotonic() - start, 0.01)

    def test_unfinished_prefix_is_queried_once_per_submission(self):
        checks = []

        class CountingEvent(DeviceEvent):
            def query(self):
                checks.append(self)
                return super().query()

        worker = self.worker(lambda stage, task: SimpleNamespace(done_event=CountingEvent(False)))
        results = [worker.enqueue_c1(request(i)).result(timeout=1) for i in range(16)]
        for item in results:
            item.done_event.ready.set()
        self.assertEqual(checks, [results[0].done_event] * 15)
        worker.drain()
        self.assertEqual(worker._published, [])

    def test_drain_does_not_drop_results_published_during_wait(self):
        entered = threading.Event()

        class PendingEvent(DeviceEvent):
            def query(self):
                entered.set()
                return super().query()

        events = [PendingEvent(False), DeviceEvent(False)]
        worker = self.worker(lambda stage, task: SimpleNamespace(
            done_event=events[task.identity.microbatch_index]))
        worker.enqueue_c1(request(0)).result(timeout=1)
        thread = threading.Thread(target=worker.drain)
        thread.start()
        try:
            self.assertTrue(entered.wait(timeout=1))
            second = worker.enqueue_c1(request(1)).result(timeout=1)
            events[0].ready.set()
            thread.join(timeout=1)
            self.assertFalse(thread.is_alive())
            self.assertEqual(worker._published, [second])
        finally:
            for event in events:
                event.ready.set()
            thread.join(timeout=1)
        worker.drain()
        self.assertEqual(worker._published, [])

    def test_queue_timeout_fails_every_pending_future_and_rejects_new_work(self):
        gate, entered = threading.Event(), threading.Event()

        def execute(stage, task):
            entered.set()
            gate.wait(timeout=1)
            return SimpleNamespace(done_event=DeviceEvent())

        worker = self.worker(execute, buffer_count=1)
        self.addCleanup(gate.set)
        first = worker.enqueue_c1(request(0))
        self.assertTrue(entered.wait(timeout=1))
        queued = [worker.enqueue_c1(request(i)) for i in (1, 2)]
        start = time.monotonic()
        with self.assertRaises(worker_module.PipelineTimeoutError):
            worker.enqueue_c1(request(3, timeout=0.02))
        self.assertLess(time.monotonic() - start, 0.3)
        for future in (first, *queued):
            self.assertTrue(future.done())
            self.assertIsInstance(future.exception(), TimeoutError)
        with self.assertRaisesRegex(RuntimeError, 'aborted'):
            worker.enqueue_c1(request(4))
        gate.set()
        worker.thread.join(timeout=1)
        self.assertFalse(worker.thread.is_alive())
        self.assertTrue(worker._quarantine)

    def test_future_timeout_and_gpu_drain_timeout_use_absolute_deadlines(self):
        from concurrent.futures import Future
        start = time.monotonic()
        with self.assertRaises(worker_module.PipelineTimeoutError):
            worker_module.wait_future(Future(), start + 0.015)
        self.assertLess(time.monotonic() - start, 0.15)
        worker = self.worker(lambda stage, task: SimpleNamespace(done_event=DeviceEvent(False)))
        future = worker.enqueue_c1(request(0))
        worker_module.wait_future(future, worker_module.deadline_after(1))
        with self.assertRaises(worker_module.PipelineTimeoutError):
            worker.drain(worker_module.deadline_after(0.015))
        self.assertIsNotNone(worker._aborted)

    def test_worker_exception_fails_queue_and_calls_failure_controller_once(self):
        gate, entered, failures = threading.Event(), threading.Event(), []

        def execute(stage, task):
            entered.set()
            gate.wait(timeout=1)
            raise ValueError('injected transport failure')

        worker = self.worker(execute, on_failure=failures.append)
        self.addCleanup(gate.set)
        first = worker.enqueue_c1(request(0))
        self.assertTrue(entered.wait(timeout=1))
        second = worker.enqueue_c2(request(0, 'C2'))
        gate.set()
        for future in (first, second):
            with self.assertRaisesRegex(ValueError, 'injected transport failure'):
                worker_module.wait_future(future, worker_module.deadline_after(1))
        worker.thread.join(timeout=1)
        worker.abort(RuntimeError('repeat abort'))
        self.assertEqual(len(failures), 1)
        self.assertEqual(len(worker._quarantine), 2)

    def test_healthy_shutdown_reuses_one_thread_across_batches(self):
        worker = self.worker(lambda stage, task: SimpleNamespace(done_event=DeviceEvent()))
        identity = worker.thread.ident
        for _ in range(3):
            future = worker.enqueue_c1(request(0))
            worker_module.wait_future(future, worker_module.deadline_after(1))
            worker.drain(worker_module.deadline_after(1))
            self.assertEqual(worker.thread.ident, identity)
            self.assertTrue(worker.thread.is_alive())
            self.assertEqual(worker._pending, {})
            self.assertEqual(worker._published, [])
        worker.close(worker_module.deadline_after(1))
        worker.close(worker_module.deadline_after(1))
        self.assertFalse(worker.thread.is_alive())
        with self.assertRaisesRegex(RuntimeError, 'closed'):
            worker.enqueue_c1(request(0))

    def test_abort_never_waits_for_blocked_device_submission(self):
        entered, gate = threading.Event(), threading.Event()

        def execute(stage, task):
            entered.set()
            gate.wait(timeout=1)
            return SimpleNamespace(done_event=DeviceEvent())

        worker = self.worker(execute)
        self.addCleanup(gate.set)
        future = worker.enqueue_c1(request(0))
        self.assertTrue(entered.wait(timeout=1))
        start = time.monotonic()
        worker.abort(RuntimeError('abort now'))
        self.assertLess(time.monotonic() - start, 0.1)
        self.assertTrue(future.done())
        self.assertTrue(worker.thread.is_alive())
        gate.set()

    def test_result_returned_after_deadline_is_quarantined_before_publication(self):
        result = SimpleNamespace(done_event=DeviceEvent())

        def execute(stage, task):
            time.sleep(0.025)
            return result

        worker = self.worker(execute)
        future = worker.enqueue_c1(request(0, timeout=0.01))
        with self.assertRaises(worker_module.PipelineTimeoutError):
            worker_module.wait_future(future, worker_module.deadline_after(1))
        worker.thread.join(timeout=1)
        self.assertTrue(any(item is result for item in worker._quarantine))


class PipelineTransportOptimizationTest(unittest.TestCase):
    def setup_worker(self, world_size=2, **kwargs):
        from tests.micro_pipeline_tensor_stub import Backend
        self.backend = Backend(world_size)
        self.module = self.backend.load()
        self.worker = self.backend.worker(self.module, **kwargs)
        self.addCleanup(CommWorkerBehaviorTest.cleanup, self.worker)

    def packet(self):
        import numpy as np
        from tests.micro_pipeline_tensor_stub import Event, Tensor
        rows = 3
        return self.module.C1Request(
            self.module.CommunicationIdentity(0, 0, 0, 0, 'C1', 0),
            time.monotonic() + 2, Event(),
            tuple(Tensor(np.arange(rows * width, dtype=float).reshape(rows, width))
                  for width in (2, 1, 3, 1, 3)),
            Tensor(np.ones((rows, 2), dtype=np.int32)),
            Tensor(np.array([0, 1, 1], dtype=np.int64)), Tensor(np.array([0, 1, 2])),
            (Tensor(3),) if self.backend.world_size == 1 else (Tensor(1), Tensor(2)),
            (1,) * self.backend.world_size, (3,) * self.backend.world_size)

    def result(self):
        return self.module.wait_future(self.worker.enqueue_c1(self.packet()), time.monotonic() + 2)

    def test_pre_reduced_counts_do_not_restack_in_worker(self):
        from dataclasses import replace
        from unittest.mock import patch
        from tests.micro_pipeline_tensor_stub import Tensor
        self.setup_worker(2)
        packet = replace(self.packet(), counts=Tensor([1, 2]))
        stack = self.backend.torch.stack
        def only_ids(values, dim=0):
            self.assertEqual(dim, 1)
            return stack(values, dim=dim)
        with patch.object(self.backend.torch, "stack", only_ids):
            result = self.module.wait_future(self.worker.enqueue_c1(packet), time.monotonic() + 2)
        self.assertEqual(result.layout.send_splits, (1, 2))

    def test_single_rank_skips_counts_stack_and_d2h_without_timing(self):
        from unittest.mock import patch
        from tests.micro_pipeline_tensor_stub import Tensor
        self.setup_worker(1, enable_timing=False)
        stack = self.backend.torch.stack
        def only_ids(values, dim=0):
            self.assertEqual(dim, 1)
            return stack(values, dim=dim)
        with patch.object(self.backend.torch, 'stack', only_ids), \
                patch.object(Tensor, 'cpu', side_effect=AssertionError('D2H')), \
                patch.object(self.module, '_cuda_event', side_effect=AssertionError('timing')):
            result = self.result()
        self.assertEqual(result.layout.send_splits, (3,))
        self.assertEqual(result.layout.recv_splits, (3,))
        self.assertEqual(result.events, ())
        self.assertEqual(self.backend.calls, [])

    def test_pinned_fallback_and_offsets_are_cached(self):
        from unittest.mock import patch
        self.setup_worker()
        with patch.object(self.backend.torch, 'empty', create=True,
                          side_effect=RuntimeError('pinning unavailable')) as allocate, \
                patch.object(self.backend.torch, 'tensor', wraps=self.backend.torch.tensor) as offsets:
            first, second = self.result(), self.result()
        self.assertEqual(allocate.call_count, 1)
        self.assertEqual(offsets.call_count, 2)
        self.assertIsNone(self.worker._pinned_splits)
        self.assertEqual(first.layout, second.layout)
        self.assertEqual([data.ndim for _, data, _ in self.backend.calls], [1, 2, 2, 2] * 2)
        self.assertEqual(len(self.backend.waited_work), 8)

    def test_pinned_copy_and_packing_precede_interruptible_metadata_wait(self):
        import numpy as np
        from unittest.mock import patch
        from tests.micro_pipeline_tensor_stub import Tensor
        self.setup_worker()
        order = []
        class Pinned(Tensor):
            def __getitem__(self, index):
                return Pinned(self.values[index])
            def copy_(self, other, non_blocking=False):
                self_test.assertTrue(non_blocking)
                order.append('copy')
                return super().copy_(other)
            def tolist(self):
                order.append('read')
                return super().tolist()
        self_test = self
        def allocate(shape, **kwargs):
            self.assertEqual(shape, (4,))
            self.assertTrue(kwargs['pin_memory'])
            return Pinned(np.empty(shape, dtype=np.int64))
        pack = self.module._pack_floats
        def packing(*args):
            order.append('pack')
            return pack(*args)
        def wait(event, deadline, phase):
            self.assertEqual(phase, 'C1 metadata D2H')
            self.assertEqual(deadline, packet.deadline)
            self.assertEqual(order, ['copy', 'copy', 'pack'])
            self.assertEqual(len(self.backend.calls), 1)
            self.assertTrue(any(isinstance(item, Tensor) and item.shape == (3, 2)
                                for item in self.worker._transport_inflight))
            order.append('wait')
        packet = self.packet()
        with patch.object(self.backend.torch, 'empty', allocate, create=True), \
                patch.object(self.module, '_pack_floats', packing), \
                patch.object(self.module, 'wait_event', wait):
            result = self.module.wait_future(self.worker.enqueue_c1(packet), time.monotonic() + 2)
        self.assertEqual(order, ['copy', 'copy', 'pack', 'wait', 'read'])
        self.assertEqual(result.layout.send_splits, (1, 2))
        self.assertEqual(result.layout.recv_splits, (2, 1))
        self.assertTrue(all(stream is self.worker.comm_stream for stream in self.backend.waited_work))

    def test_metadata_deadline_quarantines_packed_payload(self):
        import numpy as np
        from unittest.mock import patch
        from tests.micro_pipeline_tensor_stub import Tensor
        self.setup_worker()
        class Pinned(Tensor):
            def __getitem__(self, index):
                return Pinned(self.values[index])
            def copy_(self, other, **kwargs):
                return super().copy_(other)
        from tests.micro_pipeline_tensor_stub import Event
        class PendingEvent(Event):
            def query(self):
                return False
        packet = self.packet()
        from dataclasses import replace
        packet = replace(packet, deadline=time.monotonic() + 0.03)
        started = time.monotonic()
        with patch.object(self.backend.torch, 'empty',
                          lambda shape, **kwargs: Pinned(np.empty(shape, dtype=np.int64)), create=True), \
                patch.object(self.module, '_ordering_event', PendingEvent):
            with self.assertRaises(TimeoutError) as raised:
                self.module.wait_future(self.worker.enqueue_c1(packet), time.monotonic() + 1)
        self.assertLess(time.monotonic() - started, 0.3)
        self.assertIn('C1 metadata D2H', str(raised.exception.__cause__ or raised.exception))
        self.worker.thread.join(timeout=1)
        self.assertEqual(len(self.backend.calls), 1)
        self.assertTrue(any(item is self.worker._transport_inflight for item in self.worker._quarantine))
        self.assertTrue(any(isinstance(item, Tensor) and item.shape == (3, 10)
                            for item in self.worker._transport_inflight))


if __name__ == '__main__':
    unittest.main()
