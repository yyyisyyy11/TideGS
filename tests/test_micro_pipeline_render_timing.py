"""Execute the real Future/attach/render path with independent stream clocks."""

from concurrent.futures import Future
import ast
from itertools import count
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tests.micro_pipeline_tensor_stub import Backend, Event, Tensor


class TimedEvent(Event):
    def __init__(self, ms=0):
        super().__init__()
        self.ms = ms

    def record(self, stream):
        self.ms = stream.ms

    def elapsed_time(self, end):
        return end.ms - self.ms


class TimedStream:
    def __init__(self, ms):
        self.ms = ms
        self.waits = []

    def wait_event(self, event):
        self.waits.append(event)
        self.ms = max(self.ms, event.ms)


class MicroPipelineRenderTimingTest(unittest.TestCase):
    def test_render_excludes_compute_work_after_exchange(self):
        backend = Backend()
        module = backend.load()
        compute = TimedStream(7.0)  # P(i+1) ends at 7; C1(i) ended at 2.
        pipeline = SimpleNamespace(compute_stream=compute, rank=0, batch_index=1,
            _ensure_not_aborted=lambda: None, _ensure_main_thread=lambda: None,
            _deadline=lambda value: module.time.monotonic() + 1)
        identity = module.CommunicationIdentity(0, 1, 0, 0, 'C1', 0)
        result = SimpleNamespace(identity=identity, done_event=TimedEvent(2.0),
            floats=tuple(Tensor(np.zeros((1, width))) for width in (2, 1, 3, 1, 3)),
            radii=Tensor([[1, 1]]), camera_ids=Tensor([0]), gaussian_ids=Tensor([0]),
            events=(('c1_wait_start', TimedEvent()), ('c1_wait_end', TimedEvent())),
            worker_begin_ns=1, worker_end_ns=2, native_thread_id=7, thread_id=8)
        future = Future()
        future.set_result(result)
        handle = module.DistributedRasterizationHandle(pipeline, 0, 0,
            state={'C_world': [1], 'meta': {}}, phase='C1_QUEUED', c1_future=future)

        def render(state):
            compute.ms += 3.0
            return 'image', 'alpha', {}

        with patch.object(module, '_render_prepared', render), patch.object(module, '_cuda_event', TimedEvent):
            self.assertEqual(handle.wait_and_render()[0], 'image')
        self.assertEqual(compute.waits, [result.done_event])
        self.assertEqual(handle.render_start.ms, 7.0)
        self.assertEqual(handle.render_done.ms, 10.0)
        self.assertEqual(handle.timing()['render_ms'], 3.0)
        self.assertIs(handle.snapshot()['render_start'], handle.render_start)


class OrderingEventLifecycleTest(unittest.TestCase):
    def timeline_spans(self, record, anchor):
        # Execute the engine's actual event selection and CUDA-to-host conversion
        # without loading the training stack or requiring a GPU.
        path = Path(__file__).parents[1] / 'strategies/tide_engine/distributed_engine.py'
        tree = ast.parse(path.read_text())
        span_function = next(node for node in ast.walk(tree)
                             if isinstance(node, ast.FunctionDef) and node.name == '_event_span')
        selection = next(node for node in ast.walk(tree)
                         if isinstance(node, ast.Assign)
                         and any(isinstance(target, ast.Name) and target.id == 'spans'
                                 for target in node.targets)
                         and isinstance(node.value, ast.Tuple)
                         and 'IntermediateGrad' in ast.unparse(node.value))
        from strategies.tide_engine.distributed_metrics import cuda_event_offset_ms
        namespace = dict(record=record, anchor_event=anchor, anchor_host_ns=100,
                         event_offsets={}, cuda_event_offset_ms=cuda_event_offset_ms)
        exec(compile(ast.Module(body=[span_function, selection], type_ignores=[]),
                     str(path), 'exec'), namespace)
        return {name: namespace['_event_span'](start, end)
                for name, _, start, end in namespace['spans']
                if name in ('IntermediateGrad', 'FinalGrad')}

    def setup_pipeline(self):
        # Reuse the existing transport fixture without adding another test suite.
        from tests.test_micro_pipeline_segmented_transport import SegmentedTransportTest
        fixture = SegmentedTransportTest()
        self.addCleanup(fixture.doCleanups)
        fixture.setup_pipeline()
        self.fixture = fixture
        self.pipeline = fixture.pipeline
        self.worker = fixture.worker
        self.module = fixture.module
        self.pipeline.enable_timing = self.worker.enable_timing = False
        return fixture

    def finish(self, handle):
        handle.start_forward_exchange().wait_and_render()
        handle.intermediate_backward(self.fixture.loss(handle))
        handle.final_backward()

    def test_disabled_timing_keeps_only_five_ordering_events_and_no_cpu_spans(self):
        fixture = self.setup_pipeline()
        created = []
        def ordering():
            event = Event(enable_timing=False)
            created.append(event)
            return event
        with patch.object(self.module, '_cuda_event', side_effect=AssertionError('timing')), \
                patch.object(self.module, '_ordering_event', ordering):
            handle = fixture.submit()
            self.finish(handle)
            self.assertEqual(len(created), 5)
            self.assertIsNone(handle.render_start)
            self.assertIsNone(handle.render_done)
            self.assertIsNone(handle.intermediate_start)
            self.assertIsNone(handle.final_start)
            self.assertTrue(all(value == 0 for value in handle.timing().values()))
            self.assertEqual(self.timeline_spans(handle.snapshot(), None),
                             {'IntermediateGrad': None, 'FinalGrad': None})
            self.assertNotIn('intermediate_end', handle.snapshot())
            self.assertNotIn('final_end', handle.snapshot())
            self.assertFalse(any(record['thread_role'] == 'main' for record in handle.cpu_trace))
        self.pipeline.drain()
        self.assertEqual(len(self.pipeline._free_ordering_events), 3)
        self.assertEqual(len(self.worker._free_ordering_events), 2)
        self.pipeline.close()

    def test_pool_waits_for_final_consumption_and_abort_clears_free_events(self):
        fixture = self.setup_pipeline()
        old = fixture.submit()
        self.finish(old)
        local, remote = old._ordering_events(), old._worker_ordering_events()
        old.backward_done.ready = False
        newer = fixture.submit(2)
        self.assertEqual(len(self.pipeline._retired), 1)
        self.assertEqual(self.pipeline._free_ordering_events, [])
        self.assertEqual(self.worker._free_ordering_events, [])
        self.assertNotIn(newer.projection_done, local)
        old.backward_done.ready = True
        next_handle = fixture.submit(1)
        self.assertEqual(self.pipeline._retired, [])
        self.assertIn(next_handle.projection_done, local)
        self.assertEqual(set(self.worker._free_ordering_events), set(remote))
        self.pipeline.abort(RuntimeError('test abort'))
        self.assertEqual(self.pipeline._free_ordering_events, [])
        self.assertEqual(self.worker._free_ordering_events, [])
        self.assertIn(newer, self.pipeline._quarantine)
        self.assertIn(next_handle, self.pipeline._quarantine)
        self.worker._return_ordering_events(remote)
        self.assertEqual(self.worker._free_ordering_events, [])
        self.assertTrue(all(event in self.worker._quarantine for event in remote))

    def test_abort_keeps_ordering_event_before_completion_field_publication(self):
        self.setup_pipeline()
        event = self.pipeline._acquire_ordering_event()
        self.pipeline.abort(RuntimeError('record or deadline failed'))
        self.assertIn(event, self.pipeline._quarantine)
        self.assertEqual(self.pipeline._leased_ordering_events, {})
        self.assertEqual(self.pipeline._free_ordering_events, [])

    def test_enabled_timing_never_reads_elapsed_time_from_ordering_events(self):
        fixture = self.setup_pipeline()
        self.pipeline.enable_timing = self.worker.enable_timing = True
        ticks = count()
        class TimingEvent(TimedEvent):
            def record(self, stream):
                self.ms = next(ticks)

            def elapsed_time(self, end):
                if not isinstance(end, TimingEvent):
                    raise RuntimeError('ordering event used as timing endpoint')
                return super().elapsed_time(end)
        class OrderingEvent(Event):
            def elapsed_time(self, end):
                raise AssertionError('ordering event used as timing anchor')
        with patch.object(self.module, '_cuda_event', TimingEvent), \
                patch.object(self.module, '_ordering_event', OrderingEvent):
            handle = fixture.submit()
            self.finish(handle)
            timing = handle.timing()
        self.assertGreater(timing['intermediate_grad_ms'], 0)
        self.assertGreater(timing['final_grad_ms'], 0)
        spans = self.timeline_spans(handle.snapshot(), TimingEvent())
        for name in ('IntermediateGrad', 'FinalGrad'):
            self.assertIsNotNone(spans[name], name)
            self.assertGreater(spans[name][1] - spans[name][0], 0, name)
        self.assertIsInstance(handle.intermediate_done, OrderingEvent)
        self.assertIsInstance(handle.backward_done, OrderingEvent)
        self.pipeline.drain()
        self.pipeline.close()

    def test_ordering_event_factory_disables_cuda_timing(self):
        backend = Backend()
        module = backend.load()
        with patch.object(backend.torch.cuda, 'Event') as event:
            module._ordering_event()
        event.assert_called_once_with(enable_timing=False)


if __name__ == '__main__':
    unittest.main()
