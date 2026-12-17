"""Fixed-wire byte identity and bounded asynchronous encoder lifecycle."""
import unittest
from contextlib import ExitStack, contextmanager, nullcontext
from types import SimpleNamespace
from unittest import mock

import numpy as np

import torch

from storage import state_quantization_triton_batch as backend
from storage.state_fixed_quantization import encode_fixed
from storage.state_quantization import _WIDTHS
from storage.state_fixed_codebook import get_fixed_profile, get_device_thresholds


HAS_CUDA=torch.cuda.is_available()and backend.triton is not None


def state(rows,seed):
    generator=torch.Generator().manual_seed(seed)
    value=torch.randn(rows,118,generator=generator)*.01
    value[:,59:]=value[:,59:].abs().square()
    value[torch.rand(rows,118,generator=generator)<.7]=0
    return value


def snapshot(value):
    views=[]
    for kind in (0,1):
        col=kind*59
        for width in _WIDTHS:
            views.append(value[:,col:col+width]);col+=width
    return backend.snapshot_group_major(views,len(value))


class _MockEvent:
    """Deliberately unusable as a set key: waits must deduplicate by identity."""
    def __init__(self):
        self.record = mock.Mock()
        self.query = mock.Mock(return_value=True)
        self.synchronize = mock.Mock()

    def __hash__(self):
        raise AssertionError('event hashing is not identity deduplication')

    def __eq__(self, other):
        raise AssertionError('event equality is not identity deduplication')


@contextmanager
def mocked_encoder(batch=3):
    """Execute real host lifecycle with CPU buffers and mocked CUDA calls."""
    def workspace(device, capacity, *unused):
        return SimpleNamespace(
            scratch=torch.zeros(1), meta=torch.zeros(1),
            side=torch.zeros((capacity + 1, 8), dtype=torch.int32),
            side_host=torch.zeros((capacity + 1, 8), dtype=torch.int32),
            rows=torch.zeros(capacity, dtype=torch.int32),
            rows_host=torch.zeros(capacity, dtype=torch.int32),
            output=torch.zeros(64, dtype=torch.uint8),
            output_host=torch.zeros(64, dtype=torch.uint8),
            length_ready=torch.cuda.Event(), payload_ready=torch.cuda.Event(),
            busy=False, quarantined=False)

    with ExitStack() as stack:
        events = stack.enter_context(mock.patch.object(torch.cuda, 'Event', side_effect=_MockEvent))
        current = stack.enter_context(mock.patch.object(torch.cuda, 'current_stream', return_value=mock.Mock()))
        streams = [mock.Mock(), mock.Mock()]
        stack.enter_context(mock.patch.object(torch.cuda, 'Stream', side_effect=streams))
        stack.enter_context(mock.patch.object(torch.cuda, 'device', side_effect=lambda *a: nullcontext()))
        stack.enter_context(mock.patch.object(torch.cuda, 'stream', side_effect=lambda *a: nullcontext()))
        stack.enter_context(mock.patch.object(torch.Tensor, 'record_stream'))
        stack.enter_context(mock.patch.object(backend, 'supports_batch', return_value=True))
        stack.enter_context(mock.patch.object(backend, '_Workspace', side_effect=workspace))
        stack.enter_context(mock.patch.object(backend, 'get_device_codebook', return_value=(torch.zeros(1), _MockEvent())))
        stack.enter_context(mock.patch.object(backend, 'get_device_thresholds', return_value=(torch.zeros(1), _MockEvent())))
        digest = mock.Mock()
        digest.to.return_value = torch.zeros(32, dtype=torch.uint8)
        stack.enter_context(mock.patch.object(torch, 'frombuffer', return_value=digest))
        stack.enter_context(mock.patch.object(backend, 'triton', SimpleNamespace(
            cdiv=lambda n, d: (n + d - 1) // d,
            next_power_of_2=lambda n: 1 << (n - 1).bit_length())))
        kernels = {}
        for name in ('_quantize_fixed_batch_kernel', '_scan_tiles_kernel', '_pack_kernel'):
            kernels[name] = stack.enter_context(mock.patch.object(backend, name, create=True))
            kernels[name].__getitem__ = mock.Mock(return_value=mock.Mock())
        encoder = backend.BatchStateEncoder('cuda:0', max_batch_size=batch, max_inflight=1)
        staging = mock.Mock(device=encoder.device, dtype=torch.float32, ndim=1)
        staging.numel.return_value = 118
        staging.is_contiguous.return_value = True
        yield encoder, staging, events, current, kernels


class FixedEncoderEventCPU(unittest.TestCase):
    def test_trusted_submit_skips_tensor_validation_and_keeps_workspace_guards(self):
        with mocked_encoder(1) as (encoder, staging, _, _, _):
            # Pool validation already guarantees layout; no tensor metadata is read here.
            staging.is_contiguous.side_effect = AssertionError("redundant layout check")
            staging.numel.side_effect = AssertionError("redundant size check")
            ready = _MockEvent()
            pending = encoder._submit_leased([staging], [1], [ready])
            with self.assertRaisesRegex(RuntimeError, "in flight"):
                encoder._submit_leased([staging], [1], [ready])
            pending.finish()
            for inputs, rows, events in (([], [], None), ([staging] * 2, [1, 1], None),
                                          ([staging], [], None), ([staging], [1], [])):
                with self.assertRaises(ValueError):
                    encoder._submit_leased(inputs, rows, events)
            with mock.patch.object(backend, 'supports_batch', return_value=False):
                with self.assertRaises(ValueError):
                    encoder._submit_leased([staging], [1])
            encoder._failure = RuntimeError("failed")
            with self.assertRaisesRegex(RuntimeError, "broken"):
                encoder._submit_leased([staging], [1], [ready])

    def test_initialization_waits_once_and_explicit_events_deduplicate_by_identity(self):
        with mocked_encoder() as (encoder, staging, events, current, _):
            waits = encoder.encode_stream.wait_event
            self.assertEqual([id(call.args[0]) for call in waits.call_args_list],
                             [id(encoder._init_ready), id(encoder._books_ready), id(encoder._thresholds_ready)])
            waits.reset_mock(); current.reset_mock(); events.reset_mock()
            first, second = _MockEvent(), _MockEvent()
            pending = encoder.submit([staging] * 3, [1] * 3, [first, first, second])
            self.assertEqual([id(call.args[0]) for call in waits.call_args_list], [id(first), id(second)])
            current.assert_not_called()
            events.assert_not_called()
            self.assertIs(pending.length_ready, pending.slot.length_ready)

    def test_missing_readiness_uses_one_current_stream_event(self):
        shared = _MockEvent()
        for readiness in (None, (_MockEvent(), None, None), (shared, None, shared)):
            with self.subTest(readiness=readiness), mocked_encoder() as (encoder, staging, events, current, _):
                encoder.encode_stream.wait_event.reset_mock()
                current.reset_mock(); events.reset_mock()
                encoder.submit([staging] * 3, [1] * 3, readiness)
                current.assert_called_once_with(encoder.device)
                events.assert_called_once_with()
                fallback = encoder.encode_stream.wait_event.call_args_list[0].args[0]
                fallback.record.assert_called_once_with(current.return_value)
                expected = [id(fallback)] + ([] if readiness is None else list(dict.fromkeys(
                    id(e) for e in readiness if e is not None)))
                self.assertEqual([id(c.args[0]) for c in encoder.encode_stream.wait_event.call_args_list], expected)

    def test_normal_completion_reuses_events_and_completed_pending_is_independent(self):
        with mocked_encoder(1) as (encoder, staging, events, current, _):
            first = encoder.submit([staging], [1], [_MockEvent()])
            result = first.finish()
            length, payload = first.length_ready, first.payload_ready
            self.assertFalse(first.slot.busy)
            events.reset_mock(); current.reset_mock()
            second = encoder.submit([staging], [1], [_MockEvent()])
            self.assertIs(second.length_ready, length)
            length.query.side_effect = AssertionError('completed pending queried reused event')
            payload.query.side_effect = AssertionError('completed pending queried reused event')
            self.assertTrue(first.poll())
            self.assertIs(first.finish(), result)
            self.assertTrue(second.slot.busy)
            second.finish()
            self.assertIs(second.payload_ready, payload)
            self.assertEqual(length.record.call_count, 2)
            self.assertEqual(payload.record.call_count, 2)
            events.assert_not_called(); current.assert_not_called()

    def test_submit_failure_quarantines_slot_and_events(self):
        with mocked_encoder(1) as (encoder, staging, _, _, kernels):
            failure = RuntimeError('kernel submission failed')
            kernels['_quantize_fixed_batch_kernel'].__getitem__.return_value.side_effect = failure
            with self.assertRaisesRegex(RuntimeError, 'kernel submission failed'):
                encoder.submit([staging], [1], [_MockEvent()])
            self.assertIs(encoder._failure, failure)
            self.assertTrue(encoder._slots[0].busy)
            self.assertTrue(encoder._slots[0].quarantined)
            with self.assertRaisesRegex(RuntimeError, 'broken'):
                encoder.submit([staging], [1], [_MockEvent()])

    def test_poll_and_finish_failures_quarantine_slot_and_events(self):
        for method in ('poll', 'finish'):
            with self.subTest(method=method), mocked_encoder(1) as (encoder, staging, _, _, _):
                pending = encoder.submit([staging], [1], [_MockEvent()])
                failure = RuntimeError('event failed')
                if method == 'poll':
                    pending.length_ready.query.side_effect = failure
                else:
                    pending.slot.payload_ready.synchronize.side_effect = failure
                with self.assertRaisesRegex(RuntimeError, 'event failed'):
                    getattr(pending, method)()
                self.assertIs(encoder._failure, failure)
                self.assertTrue(pending.slot.busy)
                self.assertTrue(pending.slot.quarantined)
                with self.assertRaisesRegex(RuntimeError, 'broken'):
                    encoder.submit([staging], [1], [_MockEvent()])


if HAS_CUDA:
    @backend.triton.jit
    def _threshold_codes_kernel(X, THRESH, OUT, N: backend.tl.constexpr,
                                BLOCK: backend.tl.constexpr):
        lane = backend.tl.program_id(0) * BLOCK + backend.tl.arange(0, BLOCK)
        values = backend.tl.load(X + lane, lane < N, other=0.)
        codes = backend._fixed_codes(values, 1., THRESH, BLOCK)
        backend.tl.store(OUT + lane, codes, lane < N)


@unittest.skipUnless(HAS_CUDA,'requires CUDA and Triton')
class FixedEncoderGPU(unittest.TestCase):
    def test_trusted_submit_matches_public_bytes_on_reused_workspace(self):
        originals = [state(rows, rows + 71) for rows in (1, 19, 513)]
        staged = [snapshot(value.cuda()) for value in originals]
        rows = [len(value) for value in originals]
        ready = torch.cuda.Event()
        ready.record(torch.cuda.current_stream())
        for qtile in backend.SUPPORTED_QTILES:
            encoder = backend.BatchStateEncoder('cuda', max_batch_size=3, max_inflight=1,
                                                 qtile_size=qtile)
            expected = encoder.submit(staged, rows, [ready] * 3).finish()
            actual = encoder._submit_leased(staged, rows, [ready] * 3).finish()
            self.assertEqual([p.payload for p in actual], [p.payload for p in expected])
            self.assertEqual([p.zero_tiles for p in actual], [p.zero_tiles for p in expected])
            with self.assertRaises(ValueError):
                encoder._submit_leased(staged[:1], [0])
            with self.assertRaises(ValueError):
                encoder._submit_leased(staged[:1], [4097])

    def test_all_exact_threshold_boundaries_and_fp32_edges(self):
        profile = get_fixed_profile()
        thresholds, ready = get_device_thresholds('cuda')
        if ready is not None:
            torch.cuda.current_stream().wait_event(ready)
        edges = np.asarray([0, 0x80000000, 1, 0x80000001, 0x007fffff,
                            0x807fffff, 0x00800000, 0x80800000,
                            0x7f7fffff, 0xff7fffff], dtype=np.uint32).view(np.float32)
        for kind in range(2):
            for group in range(6):
                with self.subTest(kind=kind, group=group):
                    boundary = profile.thresholds[kind, group, :255]
                    values = np.concatenate((boundary, np.nextafter(boundary, np.float32(-np.inf)),
                                             np.nextafter(boundary, np.float32(np.inf)), edges))
                    table = profile.tables[kind, group]
                    clipped = np.clip(values, table[0], table[-1])
                    right = np.searchsorted(table, clipped, side='left').clip(0, 255)
                    left = (right - 1).clip(0, 255)
                    expected = np.where(np.abs(table[left] - clipped) <= np.abs(table[right] - clipped),
                                        left, right).astype(np.uint8)
                    source = torch.from_numpy(values).cuda()
                    actual = torch.empty(len(values), dtype=torch.uint8, device='cuda')
                    _threshold_codes_kernel[(backend.triton.cdiv(len(values), 1024),)](
                        source, thresholds[kind, group], actual, len(values), 1024,
                        enable_fp_fusion=False)
                    np.testing.assert_array_equal(actual.cpu().numpy(), expected)

    def test_moment_routing_and_block_prefix_on_heterogeneous_reused_batches(self):
        originals=[]
        for index,rows in enumerate((1,7,19,513,4096,2,33,127)):
            value=state(rows,180+index)
            if index%4==0:
                value.zero_();value[::2]=-0.0
            elif index%4==1:
                value[:,:59]=0
                value[:,59:]=torch.linspace(1.e-12,2.e-12,rows*59).reshape(rows,59)
            elif index%4==2:
                value[:,:59]=torch.linspace(-.02,.03,rows*59).reshape(rows,59)
                value[:,59:]=0
            originals.append(value)
        staged=[snapshot(value.cuda())for value in originals]
        # Reuse the same sidecar first with eight blocks, then with fewer.
        # Lengths in inactive rows remain stale and must never enter a prefix.
        for capacity,batches in ((2,((1,2),(0,),(3,1))),
                                 (8,(tuple(range(8)),(0,),(6,2,1),(7,)))):
            encoder=backend.BatchStateEncoder('cuda',max_batch_size=capacity,max_inflight=1)
            for indices in batches:
                sources=[originals[i]for i in indices]
                expected=[encode_fixed(value)for value in sources]
                pending=encoder.submit([staged[i]for i in indices],[len(value)for value in sources])
                payloads=pending.finish()
                lengths=[len(payload.payload)for payload in expected]
                starts=[];total=0
                for length in lengths:starts.append(total);total+=length
                side=pending.slot.side_host
                self.assertEqual(side[:len(indices),0].tolist(),starts)
                self.assertEqual(side[:len(indices),1].tolist(),lengths)
                self.assertEqual(int(side[encoder.max_batch_size,0]),total)
                self.assertEqual(pending.payload_d2h_bytes,total)
                self.assertEqual(pending.sidecar_d2h_bytes,(capacity+1)*32)
                self.assertEqual(pending.dispatch_count,3)
                self.assertEqual([payload.payload for payload in payloads],
                                 [payload.payload for payload in expected])
                self.assertEqual([payload.zero_tiles for payload in payloads],
                                 [payload.zero_tiles for payload in expected])

    def test_invalid_tile_next_to_zero_tiles_still_poisons_the_batch(self):
        tiny=torch.tensor([1],dtype=torch.int32).view(torch.float32).item()
        for column,value in ((0,float('nan')),(0,float('inf')),(59,-1.),(59,-tiny)):
            originals=[torch.zeros(7,118),state(19,61),torch.zeros(33,118)]
            originals[0][::2]=-0.0
            originals[2][0,column]=value
            encoder=backend.BatchStateEncoder('cuda',max_batch_size=8,max_inflight=1)
            staged=[snapshot(source.cuda())for source in originals]
            pending=encoder.submit(staged,[len(source)for source in originals])
            with self.subTest(column=column,value=value),self.assertRaisesRegex(ValueError,'finite values and non-negative V'):
                pending.finish()
            self.assertEqual(pending.payload_d2h_bytes,0)
            self.assertGreater(int(pending.slot.side_host[0,6]),0)
            self.assertGreater(int(pending.slot.side_host[1,6]),0)
            tiles=-int(pending.slot.side_host[2,6]);self.assertGreater(tiles,0)
            metadata=pending.slot.meta[2,:tiles].cpu()
            invalid=metadata[metadata[:,0]<0]
            self.assertGreater(len(invalid),0)
            self.assertTrue(torch.all(invalid[:,3]==0))
            self.assertTrue(torch.all(invalid[:,4]==0))
            self.assertIsInstance(encoder._failure,ValueError)
            with self.assertRaisesRegex(RuntimeError,'broken'):
                encoder.submit(staged[:1],[7])

    def test_two_inflight_slots_are_bounded_and_reusable(self):
        encoder=backend.BatchStateEncoder('cuda',max_batch_size=1,max_inflight=2)
        originals=[state(19,i)for i in range(3)]
        staged=[snapshot(x.cuda())for x in originals]
        a=encoder.submit([staged[0]],[19]);b=encoder.submit([staged[1]],[19])
        with self.assertRaisesRegex(RuntimeError,'in flight'):encoder.submit([staged[2]],[19])
        saved=a.finish()[0].payload;c=encoder.submit([staged[2]],[19])
        self.assertEqual(saved,encode_fixed(originals[0]).payload)
        self.assertEqual(b.finish()[0].payload,encode_fixed(originals[1]).payload)
        self.assertEqual(c.finish()[0].payload,encode_fixed(originals[2]).payload)
        self.assertEqual(saved,encode_fixed(originals[0]).payload)

    def test_cross_stream_ready_and_partial_tail(self):
        original=state(513,92);device=torch.device('cuda',torch.cuda.current_device())
        stream=torch.cuda.Stream(device=device)
        with torch.cuda.stream(stream):
            staged=snapshot(original.to(device));ready=torch.cuda.Event();ready.record(stream)
        encoder=backend.BatchStateEncoder(device,max_batch_size=1)
        actual=encoder.submit([staged],[513],ready_events=[ready]).finish()[0]
        self.assertEqual(actual.payload,encode_fixed(original).payload)

    def test_public_encoder_preserves_noncontiguous_inputs_and_device(self):
        source=state(19,42);expanded=torch.zeros(38,236,device='cuda')
        target=expanded[::2,::2];target.copy_(source)
        self.assertFalse(target.is_contiguous())
        payload=backend.encode_flat_state(target)
        self.assertEqual(payload.payload,encode_fixed(source).payload)



if __name__=='__main__':unittest.main()
