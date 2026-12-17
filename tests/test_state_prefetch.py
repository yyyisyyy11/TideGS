import threading
import time
from types import SimpleNamespace
import unittest
from unittest import mock

import torch

from storage.state_errors import DecoderBusy
from storage.state_prefetch import StatePrefetchManager, state_batches
from storage.state_quantization import StatePayload, CODEC_FP16


def payload():
    return StatePayload(CODEC_FP16, 1, 118 * 4, bytes(118 * 2))


class FakeUpload:
    def __init__(self, plans):
        self.prepareds = plans
        self.gpu_bytes = 100 * len(plans)
        self.stats = {"h2d_ms": 0.25}
        self.dropped = False
        self.drop_calls = 0

    def wait_ready(self):
        return self

    def drop(self):
        self.drop_calls += 1
        self.dropped = True


class FakeDecoder:
    def __init__(self):
        self.uploads = []
        self.busy = False
        self.drains = 0

    def prepare(self, value):
        return SimpleNamespace(supported=True, payload=value)

    def stage(self, plans, *, prefetch=False):
        if self.busy:
            raise DecoderBusy("budget full")
        upload = FakeUpload(plans)
        self.uploads.append(upload)
        return upload

    def drain(self):
        self.drains += 1


class PrefetchManagerTest(unittest.TestCase):
    def setUp(self):
        self.decoder = FakeDecoder()
        self.records = {i: dict(payload=payload(), step=4, version=2) for i in range(20)}
        self.generations = {}
        self.calls = []
        self.fetched = threading.Event()
        self.block_fetch = None
        self.block_encode = None

        def fetch(blocks):
            self.calls.append(list(blocks))
            self.fetched.set()
            if self.block_fetch is not None:
                self.block_fetch.wait(3)
            return {b: self.records[b] for b in blocks if b in self.records}

        def wait_encode(blocks):
            if self.block_encode is not None:
                self.block_encode.wait(3)

        factory = lambda: self.decoder
        factory.existing = lambda: self.decoder
        self.manager = StatePrefetchManager(fetch=fetch, wait_encode=wait_encode,
            stamp=lambda b: self.generations.get(b, (0, 0, 1)), decoder=factory)

    def tearDown(self):
        if self.block_fetch is not None:
            self.block_fetch.set()
        if self.block_encode is not None:
            self.block_encode.set()
        self.manager.drain(close=True)

    def wait_for(self, predicate):
        deadline = time.monotonic() + 3
        with self.manager.cv:
            while not predicate():
                remaining = deadline - time.monotonic()
                self.assertGreater(remaining, 0)
                self.manager.cv.wait(min(remaining, 0.02))

    def test_wide_groups_respect_original_arena_and_preserve_order(self):
        blocks = list(range(19))
        for budget, expected in ((16 * 1024**2, [16, 3]), (4096, [8, 8, 3]),
                                 (1280, [4, 4, 4, 4, 3])):
            self.decoder.workspace_bytes = budget
            groups = list(state_batches(blocks, self.records, 16, self.decoder))
            self.assertEqual(list(map(len, groups)), expected)
            self.assertEqual([b for group in groups for b in group], blocks)

    def test_wide_prefetch_releases_upload_only_after_all_sixteen_claims(self):
        self.manager.batch_size = 16
        self.decoder.workspace_bytes = 16 * 1024**2
        self.manager.request(128, range(19), [], 64)
        self.manager.admission_ready(64)
        self.wait_for(lambda: len(self.manager.tickets) == 19)
        self.assertEqual([len(batch) for batch in self.calls], [16, 3])
        first, tail = self.decoder.uploads
        upper = self.manager.claim(128, list(range(8, 16)))
        self.assertEqual([t.index for t in upper.values()], list(range(8, 16)))
        self.manager.release(upper.values(), consumed=True)
        self.assertFalse(first.dropped)
        self.manager.release(self.manager.claim(128, list(range(8))).values(), consumed=True)
        self.assertEqual(first.drop_calls, 1)
        self.assertFalse(tail.dropped)
        self.manager.retire(128)
        self.assertEqual(tail.drop_calls, 1)
        self.assertEqual(self.manager.snapshot(128)["state_prefetch_bytes_live"], 0)

    def test_request_is_enqueue_only_and_gate_excludes_current_plan(self):
        self.manager.request(128, [1, 2, 3], [1, 3], 64)
        self.assertFalse(self.fetched.wait(0.03))
        self.assertEqual(self.decoder.uploads, [])
        self.manager.admission_ready(64)
        self.wait_for(lambda: (128, 2) in self.manager.tickets)
        self.assertEqual(self.calls, [[2]])
        self.assertNotIn((128, 1), self.manager.tickets)

    def test_worker_orders_a_request_once_across_batches(self):
        with mock.patch("storage.state_prefetch.sorted", wraps=sorted, create=True) as order:
            self.manager.request(128, reversed(range(20)), [4, 9], 64)
            self.manager.admission_ready(64)
            self.wait_for(lambda: len(self.manager.tickets) == 18)
            self.assertEqual(order.call_count, 1)
            self.assertEqual([len(batch) for batch in self.calls], [8, 8, 2])
            self.assertEqual(sum(self.calls, []), [i for i in range(20) if i not in (4, 9)])

    def test_pending_encode_and_generation_change_cannot_publish_stale_bytes(self):
        self.block_encode = threading.Event()
        self.manager.request(128, [2], [], 64)
        self.manager.admission_ready(64)
        self.wait_for(lambda: self.manager.active)
        self.assertEqual(self.calls, [])
        self.block_fetch = threading.Event()
        self.block_encode.set()
        self.assertTrue(self.fetched.wait(1))
        self.generations[2] = (1, 0, 2)
        self.block_fetch.set()
        self.wait_for(lambda: not self.manager.active)
        self.assertEqual(self.manager.tickets, {})

    def test_partial_shared_upload_lives_until_last_consumption(self):
        self.manager.request(128, [1, 2], [], 64)
        self.manager.admission_ready(64)
        self.wait_for(lambda: len(self.manager.tickets) == 2)
        first = self.manager.claim(128, [1])[1]
        second = self.manager.claim(128, [2])[2]
        self.assertIs(first.uploaded, second.uploaded)
        self.assertNotEqual(first.index, second.index)
        self.manager.release([first], consumed=True)
        self.assertFalse(first.uploaded.dropped)
        self.assertEqual(self.manager.snapshot(128)["state_prefetch_bytes_live"], 200)
        self.manager.release([second], consumed=True)
        self.manager.release([first, second], consumed=True)  # idempotent error cleanup
        self.assertTrue(first.uploaded.dropped)
        stats = self.manager.snapshot(128)
        self.assertEqual(stats["state_prefetch_bytes_live"], 0)
        self.assertEqual(stats["state_prefetch_hits"], 2)
        self.assertEqual(stats["state_prefetch_consumed"], 2)

    def test_reconcile_remove_readd_during_read_does_not_overwrite_upload(self):
        self.block_fetch = threading.Event()
        self.manager.request(128, [1, 2], [], 64)
        self.manager.admission_ready(64)
        self.assertTrue(self.fetched.wait(1))
        self.manager.reconcile(128, [1], [])
        self.manager.reconcile(128, [1, 2], [])
        self.block_fetch.set()
        self.wait_for(lambda: len(self.manager.tickets) == 2 and not self.manager.active)
        self.assertEqual(len(self.manager.upload_refs), 1)
        self.assertEqual(sum(self.manager.upload_refs.values()), 2)
        self.assertEqual(sum(not u.dropped for u in self.decoder.uploads), 1)

    def test_reconcile_is_enqueue_only_and_preserves_shared_survivor(self):
        self.manager.request(128, [1, 2], [], 64)
        self.manager.admission_ready(64)
        self.wait_for(lambda: len(self.manager.tickets) == 2)
        upload = self.manager.tickets[(128, 1)].uploaded
        # If reconcile called CUDA drop synchronously this lock would deadlock
        # a real callback; our fake records the calling thread instead.
        drops = []
        original = upload.drop
        upload.drop = lambda: (drops.append(threading.get_ident()), original())
        self.manager.reconcile(128, [1], [])
        self.wait_for(lambda: not self.manager.deferred_releases and not self.manager.active)
        self.assertEqual(drops, [])
        self.assertFalse(upload.dropped)
        self.manager.reconcile(128, [], [])
        self.wait_for(lambda: upload.dropped)
        self.assertTrue(all(t != threading.get_ident() for t in drops))

    def test_budget_full_drops_speculation_and_demand_never_waits_worker(self):
        self.decoder.busy = True
        self.manager.request(128, [1, 2], [], 64)
        self.manager.admission_ready(64)
        self.wait_for(lambda: self.manager.snapshot(128)["state_prefetch_dropped"] == 2)
        self.assertEqual(self.manager.claim(128, [1, 2]), {})
        self.block_fetch = threading.Event()
        self.manager.request(192, [3], [], 128)
        self.manager.admission_ready(128)
        self.wait_for(lambda: self.manager.active)
        with self.manager.demand():
            self.assertEqual(self.manager.claim(192, [3]), {})
        self.block_fetch.set()

    def test_budget_precheck_skips_fetch_prepare_and_stage(self):
        self.decoder.can_stage_prefetch = mock.Mock(return_value=False)
        with mock.patch.object(self.decoder, "prepare") as prepare, mock.patch.object(
            self.decoder, "stage"
        ) as stage:
            self.manager.request(128, [1, 2], [], 64)
            self.manager.admission_ready(64)
            self.wait_for(lambda: not self.manager.active and
                self.manager.snapshot(128)["state_prefetch_dropped"] == 2)
            self.decoder.can_stage_prefetch.assert_called_once_with()
            self.assertEqual(self.calls, [])
            prepare.assert_not_called()
            stage.assert_not_called()
            self.assertEqual(self.manager.claim(128, [1, 2]), {})
            self.assertIsNone(self.manager.requests[128].error)

    def test_stage_busy_after_precheck_or_without_precheck(self):
        self.decoder.busy = True
        for target, has_precheck in ((128, False), (192, True)):
            with self.subTest(has_precheck=has_precheck):
                if has_precheck:
                    self.decoder.can_stage_prefetch = mock.Mock(return_value=True)
                with mock.patch.object(self.decoder, "prepare", wraps=self.decoder.prepare) as prepare, \
                     mock.patch.object(self.decoder, "stage", wraps=self.decoder.stage) as stage:
                    self.manager.request(target, [1, 2], [], target - 64)
                    self.manager.admission_ready(target - 64)
                    self.wait_for(lambda: not self.manager.active and
                        self.manager.snapshot(target)["state_prefetch_dropped"] == 2)
                    self.assertEqual(self.calls[-1], [1, 2])
                    self.assertEqual(prepare.call_count, 2)
                    stage.assert_called_once_with(mock.ANY, prefetch=True)
                    self.assertEqual(self.manager.claim(target, [1, 2]), {})
                    self.assertIsNone(self.manager.requests[target].error)
                    self.assertEqual(self.decoder.uploads, [])
                    if has_precheck:
                        self.decoder.can_stage_prefetch.assert_called_once_with()

    def test_busy_identity_and_subclass_backpressure(self):
        from storage.state_errors import DecoderBusy as RealDecoderBusy

        class BusySubclass(RealDecoderBusy):
            pass

        class DecoderBusy(Exception):
            pass

        self.manager.request(128, [1, 2], [], 64)
        req = self.manager.requests[128]
        for error_type in (RealDecoderBusy, BusySubclass):
            with self.subTest(error_type=error_type), mock.patch.object(
                    self.decoder, "stage", side_effect=error_type("busy")):
                before = self.manager.snapshot(128)["state_prefetch_dropped"]
                self.manager._prefetch(req, [1, 2])
                self.assertEqual(self.manager.snapshot(128)["state_prefetch_dropped"], before + 2)
        error = DecoderBusy("unrelated")
        with mock.patch.object(self.decoder, "stage", side_effect=error):
            with self.assertRaises(DecoderBusy) as caught:
                self.manager._prefetch(req, [1, 2])
        self.assertIs(caught.exception, error)
        self.assertEqual(self.manager.snapshot(128)["state_prefetch_dropped"], 4)

    def test_prefetch_callbacks_run_outside_condition(self):
        self.manager.request(128, [1], [], 64)
        req = self.manager.requests[128]
        callbacks = []

        def unlocked(name, callback):
            def call(*args, **kwargs):
                self.assertFalse(self.manager.cv._is_owned(), name)
                callbacks.append(name)
                return callback(*args, **kwargs)
            return call

        with mock.patch.object(self.manager, "wait_encode", unlocked("wait_encode", self.manager.wait_encode)), \
             mock.patch.object(self.manager, "fetch", unlocked("fetch", self.manager.fetch)), \
             mock.patch.object(self.decoder, "prepare", unlocked("prepare", self.decoder.prepare)), \
             mock.patch.object(self.decoder, "stage", unlocked("stage", self.decoder.stage)), \
             mock.patch.object(FakeUpload, "wait_ready", unlocked("wait_ready", FakeUpload.wait_ready)):
            self.manager._prefetch(req, [1])
        self.assertEqual(callbacks, ["wait_encode", "fetch", "prepare", "stage", "wait_ready"])
        upload = self.decoder.uploads[0]
        self.assertEqual(self.manager.upload_refs[upload], 1)
        stats = self.manager.snapshot(128)
        self.assertEqual(stats["state_prefetch_ready"], 1)
        self.assertEqual(stats["state_prefetch_bytes_live"], 100)
        self.assertEqual(stats["state_prefetch_bytes_peak"], 100)
        self.assertEqual(stats["state_h2d_ms"], 0.25)

    def test_upload_cleanup_once_outside_lock(self):
        for reason in ("cancelled", "stale", "stopping", "duplicate", "wait_error", "stamp_error", "drop_error"):
            with self.subTest(reason=reason):
                self.manager.request(128, [1], [], 64)
                req = self.manager.requests[128]
                stamp = self.manager.stamp(1)
                prepared = [self.decoder.prepare(self.records[1]["payload"])]
                upload = FakeUpload(prepared)
                error = RuntimeError(reason)

                def wait_ready():
                    self.assertFalse(self.manager.cv._is_owned())
                    if reason in ("cancelled", "drop_error"):
                        self.manager.reconcile(128, [], [])
                    elif reason == "stale":
                        self.generations[1] = (9, 9, 9)
                    elif reason == "stopping":
                        with self.manager.cv:
                            self.manager.stopping = True
                    elif reason == "duplicate":
                        with self.manager.cv:
                            self.manager.tickets[(128, 1)] = mock.sentinel.ticket
                    elif reason == "wait_error":
                        raise error

                def drop():
                    self.assertFalse(self.manager.cv._is_owned())
                    upload.drop_calls += 1
                    if reason in ("drop_error", "wait_error", "stamp_error"):
                        raise RuntimeError("cleanup failed") if reason != "drop_error" else error

                upload.wait_ready, upload.drop = wait_ready, drop
                try:
                    with mock.patch.object(self.manager, "stamp", side_effect=error) if reason == "stamp_error" else mock.patch.object(
                            self.manager, "stamp", wraps=self.manager.stamp):
                        if reason in ("wait_error", "stamp_error", "drop_error"):
                            with self.assertRaises(RuntimeError) as caught:
                                self.manager._await_and_publish_upload(req, upload, prepared,
                                    [(1, self.records[1], stamp)])
                            self.assertIs(caught.exception, error)
                        else:
                            self.manager._await_and_publish_upload(req, upload, prepared,
                                [(1, self.records[1], stamp)])
                    self.assertEqual(upload.drop_calls, 1)
                    self.assertNotIn(upload, self.manager.upload_refs)
                    self.assertEqual(self.manager.snapshot(128)["state_prefetch_bytes_live"], 0)
                finally:
                    with self.manager.cv:
                        self.manager.stopping = False
                        self.manager.tickets.clear()
                    self.generations.clear()

    def test_stage_busy_keeps_ssd_read_in_clean_cache_for_foreground(self):
        from storage.tiered_cache_manager import TieredCacheManager

        storage = SimpleNamespace(read_block_states=mock.Mock(
            side_effect=lambda blocks: {b: self.records[b] for b in blocks}))
        cache = TieredCacheManager(storage, max_ram_gb=1, block_size=1,
                                  point_dim=59, verbose=False)
        self.addCleanup(cache.shutdown)
        self.manager.fetch = cache.state_prefetch
        self.decoder.can_stage_prefetch = mock.Mock(return_value=True)
        self.decoder.busy = True
        with mock.patch.object(self.decoder, "stage", wraps=self.decoder.stage) as stage:
            self.manager.request(128, [1, 2], [], 64)
            self.manager.admission_ready(64)
            self.wait_for(lambda: not self.manager.active and
                self.manager.snapshot(128)["state_prefetch_dropped"] == 2)
            stage.assert_called_once_with(mock.ANY, prefetch=True)
        self.assertEqual(self.manager.claim(128, [1, 2]), {})
        self.assertIsNone(self.manager.requests[128].error)
        self.assertEqual(set(cache._clean_state_read_cache), {1, 2})
        foreground = cache.state_prefetch([1, 2])
        storage.read_block_states.assert_called_once_with([1, 2])
        for block in (1, 2):
            self.assertIs(foreground[block]["payload"], self.records[block]["payload"])
            self.assertEqual(foreground[block], self.records[block])
            self.assertIsNone(cache.peek_block_state(block))
        self.assertEqual(cache.state_payloads, {})

    def test_retire_bounds_request_history_but_keeps_final_metrics(self):
        for target in range(1, 31):
            self.manager.request(target, [], [], target - 1)
            self.manager.admission_ready(target - 1)
            self.manager.retire(target)
        self.assertEqual(self.manager.requests, {})
        self.assertLessEqual(len(self.manager.ready_sources), 1)
        self.assertEqual(len(self.manager.snapshot()), 30)

    def test_drain_waits_inflight_and_preserves_final_counters(self):
        self.block_fetch = threading.Event()
        self.manager.request(128, [1], [], 64)
        self.manager.admission_ready(64)
        self.assertTrue(self.fetched.wait(1))
        done = threading.Event()
        thread = threading.Thread(target=lambda: (self.manager.drain(), done.set()))
        thread.start()
        self.assertFalse(done.wait(0.03))
        self.block_fetch.set()
        self.assertTrue(done.wait(1))
        thread.join()
        self.assertEqual(self.manager.snapshot(128)["state_prefetch_bytes_live"], 0)
        self.assertEqual(self.manager.snapshot(128)["state_prefetch_drain_count"], 1)
        self.assertGreaterEqual(self.decoder.drains, 1)

    def test_close_error_unpauses_joins_and_preserves_first_error(self):
        self.manager.request(128, [], [], 64)
        self.decoder.drain = lambda: (_ for _ in ()).throw(RuntimeError("decoder drain error"))
        with self.assertRaisesRegex(RuntimeError, "decoder drain error"):
            self.manager.drain(close=True)
        self.assertFalse(self.manager.thread.is_alive())
        self.assertEqual(self.manager.paused, 0)
        self.assertEqual(self.manager.requests, {})
        self.assertEqual(self.manager.ready_sources, set())
        self.decoder.drain = lambda: None

    def test_upload_wait_failure_drops_lease_and_surfaces_at_claim(self):
        original = self.decoder.stage

        def stage(*args, **kwargs):
            upload = original(*args, **kwargs)
            upload.wait_ready = lambda: (_ for _ in ()).throw(RuntimeError("upload failed"))
            return upload

        self.decoder.stage = stage
        self.manager.request(128, [1], [], 64)
        self.manager.admission_ready(64)
        self.wait_for(lambda: self.manager.requests[128].error is not None)
        self.assertTrue(self.decoder.uploads[0].dropped)
        with self.assertRaisesRegex(RuntimeError, "prefetch failed"):
            self.manager.claim(128, [1])


class PrefetchBudgetForwardingTest(unittest.TestCase):
    def test_dedicated_request_does_not_race_paired_parameter_prefetch(self):
        from storage.tiered_cache_manager import TieredCacheManager
        from strategies.tide_engine.gpu_resident_optimizer import GPUResidentAdam

        first_read, release = threading.Event(), threading.Event()
        record = dict(payload=payload(), step=4, version=2)

        def read(blocks):
            if not first_read.is_set():
                first_read.set()
                self.assertTrue(release.wait(5))
            return {block: record for block in blocks}

        storage = SimpleNamespace(read_block_states=mock.Mock(side_effect=read))
        cache = TieredCacheManager(storage, max_ram_gb=1, block_size=1, point_dim=59, verbose=False)
        self.addCleanup(cache.shutdown)
        opt = GPUResidentAdam(batch_size=2, block_size=1, capacity_blocks=4, device="cpu")
        self.addCleanup(opt.close)
        self.addCleanup(release.set)
        with mock.patch.object(opt, "_use_batch_state_decoding", return_value=True):
            opt.enable_state_extent(cache)
        opt._state_batch_decoder = FakeDecoder()
        self.assertTrue(cache.state_prefetch_enabled)
        opt.request_state_prefetch(3, [1], [], current_iteration=1)
        self.assertFalse(cache.state_prefetch_enabled)
        opt.state_prefetch_admission_ready(1)
        self.assertTrue(first_read.wait(5))
        try:
            cache._prefetch_states_for([1])
        finally:
            release.set()
        opt.drain_state_prefetch()
        self.assertEqual(cache.state_prefetch([1])[1], record)
        storage.read_block_states.assert_called_once_with([1])
        self.assertEqual(cache.state_prefetch([2])[2], record)
        self.assertEqual(storage.read_block_states.call_count, 2)

    def test_without_dedicated_manager_keeps_paired_state_reads(self):
        from strategies.tide_engine.gpu_resident_optimizer import GPUResidentAdam

        cache = SimpleNamespace(enable_state_prefetch=mock.Mock(), state_prefetch_enabled=True)
        opt = GPUResidentAdam(batch_size=2, block_size=1, capacity_blocks=4, device="cpu")
        self.addCleanup(opt.close)
        opt.enable_state_extent(cache)
        opt.request_state_prefetch(3, [1], [], current_iteration=1)
        cache.enable_state_prefetch.assert_called_once_with(True)

    def test_enable_state_extent_forwards_only_explicit_prefetch_budget(self):
        from strategies.tide_engine.gpu_resident_optimizer import GPUResidentAdam

        for budget in (None, 1024):
            with self.subTest(prefetch_bytes=budget), mock.patch(
                "storage.state_dequantization_triton_batch.BatchStateDecoder"
            ) as decoder:
                optimizer = GPUResidentAdam(
                    batch_size=2, block_size=4, capacity_blocks=4, device="cpu")
                try:
                    cache = SimpleNamespace()
                    if budget is None:
                        optimizer.enable_state_extent(cache)
                    else:
                        optimizer.enable_state_extent(cache, prefetch_bytes=budget)
                    decoder.assert_not_called()  # Construction stays lazy.
                    self.assertIs(optimizer._get_state_batch_decoder(), decoder.return_value)
                    self.assertIs(optimizer._get_state_batch_decoder(), decoder.return_value)
                    expected = {"device": optimizer.device, "max_batch_size": 16}
                    if budget is not None:
                        expected["prefetch_bytes"] = budget
                    decoder.assert_called_once_with(**expected)
                finally:
                    optimizer.close()


if __name__ == "__main__":
    unittest.main()
