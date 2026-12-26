"""Compressed state lookahead, with no optimizer/residency lock dependency.

The condition protects tickets only. IO, encode barriers, decoder calls and
CUDA waits always run outside it. The worker never calls into the optimizer's
state lock: a foreground admission may hold that lock while draining us.
"""

from dataclasses import dataclass
from itertools import islice
from contextlib import contextmanager, nullcontext
import threading
import time
from .state_errors import DecoderBusy
from .state_quantization import StatePayload


def upload_control_bytes(count):
    return max(8, count) * 32


def state_batches(blocks, records, batch_size, decoder):
    """Split oversized legacy batches before staging in a bounded upload arena."""
    budget = getattr(decoder, "workspace_bytes", None)
    for offset in range(0, len(blocks), batch_size):
        group = blocks[offset:offset + batch_size]
        # The standard arena holds eight worst-case historical FP32 blocks.
        if budget is not None and len(group) > 1 and (len(group) > 8 or budget < 16 * 1024**2):
            used = upload_control_bytes(len(group))
            for block in group:
                record = records.get(block)
                if record is not None:
                    payload = record.get("payload", record.get("tensor"))
                    if isinstance(payload, StatePayload):
                        used = (used + 15) // 16 * 16 + len(payload.payload)
            if used > budget:
                yield from state_batches(group, records, batch_size // 2, decoder)
                continue
        yield group


@contextmanager
def state_range(name, target):
    """NVTX marks host work; CUDA durations come from decoder events only."""
    pushed = False
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.nvtx.range_push(f"{name}[target={int(target)}]")
            pushed = True
        yield
    finally:
        if pushed:
            torch.cuda.nvtx.range_pop()


METRIC_FIELDS = (
    "state_fetch_ms", "state_parsepack_ms", "state_h2d_ms",
    "state_decode_kernel_ms", "state_restore_wait_ms", "state_prefetch_hits",
    "state_prefetch_misses", "state_prefetch_stale", "state_prefetch_dropped",
    "state_prefetch_bytes_live", "state_prefetch_bytes_peak",
    "state_prefetch_requested", "state_prefetch_ready", "state_prefetch_consumed",
    "state_prefetch_drain_count", "state_prefetch_drain_wait_ms",
)


def empty_metrics():
    return {key: 0.0 if key.endswith("_ms") else 0 for key in METRIC_FIELDS}


@dataclass
class PrefetchTicket:
    block_id: int
    target: int
    stamp: object
    record: dict
    prepared: object
    uploaded: object
    index: int
    released: bool = False


@dataclass
class _Request:
    target: int
    source: int
    desired: set
    pending: object = None
    error: object = None


class StatePrefetchManager:
    """One worker, gated by current-plan admission, staging bytes only.

    ``stamp`` returns None for a resident/ineligible block, otherwise an
    immutable generation/owner/version tuple. Decoder owns the prefetch byte
    budget, including cancelled but not yet completed CUDA allocations.
    """

    def __init__(self, *, fetch, wait_encode, stamp, decoder, batch_size=8, hold_reads=None):
        self.fetch = fetch
        self.hold_reads = hold_reads
        self.wait_encode = wait_encode
        self.stamp = stamp
        self.decoder = decoder
        self.batch_size = int(batch_size)
        self.cv = threading.Condition()
        self.requests = {}
        self.ready_sources = set()
        self.tickets = {}
        self.metrics = {}
        self.events = []
        self.capture_spans = True
        self.deferred_releases = []
        self.active = False
        self.paused = 0
        self.stopping = False
        self.upload_refs = {}  # uploaded -> number of cached/claimed tickets
        self.thread = threading.Thread(target=self._run, name="state-prefetch", daemon=True)
        self.thread.start()

    def _stats(self, target):
        return self.metrics.setdefault(int(target), empty_metrics())

    def add(self, target, **values):
        with self.cv:
            stats = self._stats(target)
            for name, value in values.items():
                stats[name] += value

    def span(self, target, name, lane, start_ns, *, byte_count=0, detail=""):
        if not self.capture_spans:
            return
        with self.cv:
            self.events.append(dict(name=name, lane=lane, start_ns=start_ns,
                end_ns=time.monotonic_ns(), target_iteration=int(target),
                bytes=int(byte_count), detail=detail, timing_source="host_monotonic",
                thread_id=threading.get_ident()))

    def request(self, target, predicted, current_resident, source):
        # Intentionally enqueue only; no decoder factory, cache access or IO.
        target = int(target)
        desired = {int(b) for b in predicted} - {int(b) for b in current_resident}
        with self.cv:
            if self.stopping:
                return
            req = self.requests.get(target)
            if req is None:
                req = _Request(target, int(source), desired)
                self.requests[target] = req
            else:
                # Replace the request generation so an in-flight read cannot
                # publish across remove/re-add reconciliation.
                req = self._replacement(target, int(source), desired)
                self.requests[target] = req
            self._stats(target)["state_prefetch_requested"] += len(desired)
            self.cv.notify_all()

    def _replacement(self, target, source, desired):
        ready = {b for t, b in self.tickets if t == target}
        return _Request(target, source, desired, iter(sorted(desired - ready)))

    def admission_ready(self, source):
        with self.cv:
            self.ready_sources.add(int(source))
            self.cv.notify_all()

    def reconcile(self, target, actual, current_resident):
        target = int(target)
        desired = {int(b) for b in actual} - {int(b) for b in current_resident}
        removed = []
        with self.cv:
            req = self.requests.get(target)
            if req is None:
                return
            self.requests[target] = self._replacement(target, req.source, desired)
            for key, ticket in list(self.tickets.items()):
                if key[0] == target and key[1] not in desired:
                    removed.append(self.tickets.pop(key))
            self._stats(target)["state_prefetch_dropped"] += len(removed)
            self.deferred_releases.extend(removed)
            self.cv.notify_all()

    @contextmanager
    def demand(self):
        with self.cv:
            self.paused += 1
        try:
            # Borrow an active upload's CPU records before claiming tickets.
            # A concurrent upload can finish and drop its lease during eviction.
            with self.hold_reads() if self.hold_reads else nullcontext():
                yield
        finally:
            with self.cv:
                self.paused -= 1
                self.cv.notify_all()

    def _work(self):
        if self.paused:
            return None
        for req in self.requests.values():
            if req.source in self.ready_sources and req.error is None:
                if req.pending is None:
                    req.pending = iter(sorted(req.desired))
                blocks = list(islice(req.pending, self.batch_size))
                if blocks:
                    return req, blocks
        return None

    def _run(self):
        while True:
            with self.cv:
                work = self._work()
                while work is None and not self.deferred_releases and not self.stopping:
                    self.cv.wait()
                    work = self._work()
                if self.stopping:
                    return
                removed, self.deferred_releases = self.deferred_releases, []
                self.active = True
            try:
                if removed:
                    self.release(removed)
                if work is not None:
                    req, blocks = work
                    with self.hold_reads(blocks) if self.hold_reads else nullcontext():
                        self._prefetch(req, blocks)
            except BaseException as error:
                # CPU validation failures remain visible to target admission.
                with self.cv:
                    if work is not None:
                        req.error = error
            finally:
                with self.cv:
                    self.active = False
                    self.cv.notify_all()

    def _prefetch(self, req, blocks):
        fetched = self._filter_and_fetch(req, blocks)
        if fetched is None:
            return
        decoder, blocks, stamps, records = fetched
        for group in state_batches(blocks, records, self.batch_size, decoder):
            prepared, selected = self._prepare_candidates(req, decoder, group, stamps, records)
            if not prepared:
                continue
            uploaded = self._stage_prefetch_upload(req, decoder, prepared)
            if uploaded is not None:
                self._await_and_publish_upload(req, uploaded, prepared, selected)

    def _filter_and_fetch(self, req, blocks):
        self.wait_encode(blocks)
        stamps = {b: self.stamp(b) for b in blocks}
        blocks = [b for b in blocks if stamps[b] is not None]
        if not blocks:
            return
        decoder = self.decoder()
        can_stage = getattr(decoder, "can_stage_prefetch", None)
        if callable(can_stage) and not can_stage():
            self.add(req.target, state_prefetch_dropped=len(blocks))
            return
        with self.cv:
            if self.paused or self.stopping or self.requests.get(req.target) is not req:
                self._stats(req.target)["state_prefetch_dropped"] += len(blocks)
                return
        started = time.monotonic_ns()
        with state_range("state_prefetch_fetch", req.target):
            try:
                records = self.fetch(blocks)
            except (OSError, EOFError):
                # Only a speculative file read is retryable. Demand can now
                # read it directly. Validation, encode and CUDA errors propagate.
                self.add(req.target, state_prefetch_dropped=len(blocks))
                return
            finally:
                self.add(req.target, state_fetch_ms=(time.monotonic_ns() - started) / 1e6)
                self.span(req.target, "state_fetch", "state-prefetch-cpu", started)
        return decoder, blocks, stamps, records

    def _prepare_candidates(self, req, decoder, blocks, stamps, records):
        prepared, selected = [], []
        started = time.monotonic_ns()
        for block in blocks:
            record = records.get(block)
            if record is None or self.stamp(block) != stamps[block]:
                continue
            value = record.get("payload", record.get("tensor"))
            if not isinstance(value, StatePayload):
                continue
            with state_range("state_prefetch_parse", req.target):
                plan = decoder.prepare(value)
            if plan.supported:
                prepared.append(plan)
                selected.append((block, record, stamps[block]))
        self.add(req.target, state_parsepack_ms=(time.monotonic_ns() - started) / 1e6)
        self.span(req.target, "state_parsepack", "state-prefetch-cpu", started)
        return prepared, selected

    def _stage_prefetch_upload(self, req, decoder, prepared):
        with self.cv:
            cancelled = self.paused or self.stopping
        if cancelled:
            self.add(req.target, state_prefetch_dropped=len(prepared))
            return
        try:
            return decoder.stage(prepared, prefetch=True)
        except DecoderBusy:
            self.add(req.target, state_prefetch_dropped=len(prepared))
            return

    def _await_and_publish_upload(self, req, uploaded, prepared, selected):
        published = False
        error = None
        try:
            uploaded.wait_ready()
            self.add(req.target, state_h2d_ms=float(uploaded.stats.get("h2d_ms", 0.0)),
                     state_parsepack_ms=float(uploaded.stats.get("pack_ms", 0.0)))
            valid = []
            for index, (block, record, stamp) in enumerate(selected):
                if self.stamp(block) == stamp:
                    valid.append(PrefetchTicket(block, req.target, stamp, record,
                                                prepared[index], uploaded, index))
            with self.cv:
                valid = [t for t in valid if self.requests.get(req.target) is req
                         and t.block_id in req.desired and not self.stopping
                         and (req.target, t.block_id) not in self.tickets]
                for ticket in valid:
                    self.tickets[(req.target, ticket.block_id)] = ticket
                if valid:
                    self.upload_refs[uploaded] = len(valid)
                    stats = self._stats(req.target)
                    stats["state_prefetch_ready"] += len(valid)
                    stats["state_prefetch_bytes_live"] += int(uploaded.gpu_bytes)
                    stats["state_prefetch_bytes_peak"] = max(stats["state_prefetch_bytes_peak"],
                                                             stats["state_prefetch_bytes_live"])
                self._stats(req.target)["state_prefetch_stale"] += len(selected) - len(valid)
                published = bool(valid)
        except BaseException as exc:
            error = exc
            raise
        finally:
            if not published:
                try:
                    uploaded.drop()
                except BaseException:
                    if error is None:
                        raise

    def claim(self, target, blocks):
        result, stale = {}, []
        with self.cv:
            req = self.requests.get(int(target))
            if req is not None and req.error is not None:
                raise RuntimeError(f"state prefetch failed for target {target}") from req.error
            candidates = {b: self.tickets.pop((int(target), int(b)), None) for b in blocks}
        try:
            for block, ticket in candidates.items():
                if ticket is not None and self.stamp(int(block)) == ticket.stamp:
                    result[int(block)] = ticket
                elif ticket is not None:
                    stale.append(ticket)
        except BaseException:
            try:
                self.release([t for t in candidates.values() if t is not None])
            except BaseException:
                pass
            raise
        self.add(target, state_prefetch_stale=len(stale),
                 state_prefetch_misses=len(blocks) - len(result))
        self.release(stale)
        return result

    def release(self, tickets, *, consumed=False):
        drops = []
        with self.cv:
            for ticket in tickets:
                if ticket.released:
                    continue
                ticket.released = True
                if consumed:
                    stats = self._stats(ticket.target)
                    stats["state_prefetch_hits"] += 1
                    stats["state_prefetch_consumed"] += 1
                count = self.upload_refs.get(ticket.uploaded, 0) - 1
                if count <= 0:
                    self.upload_refs.pop(ticket.uploaded, None)
                    self._stats(ticket.target)["state_prefetch_bytes_live"] -= int(ticket.uploaded.gpu_bytes)
                    drops.append(ticket.uploaded)
                else:
                    self.upload_refs[ticket.uploaded] = count
        first_error = None
        for uploaded in drops:
            try:
                uploaded.drop()
            except BaseException as error:
                if first_error is None:
                    first_error = error
        if first_error is not None:
            raise first_error

    def invalidate(self, blocks):
        removed = []
        blocks = set(blocks)
        with self.cv:
            for key, ticket in list(self.tickets.items()):
                if ticket.block_id in blocks:
                    removed.append(self.tickets.pop(key))
                    self._stats(ticket.target)["state_prefetch_stale"] += 1
        self.release(removed)

    def retire(self, target):
        """Bound ticket/request history; metric history intentionally survives."""
        removed = []
        with self.cv:
            for key in list(self.requests):
                if key <= int(target):
                    self.requests.pop(key)
            for key, ticket in list(self.tickets.items()):
                if key[0] <= int(target):
                    removed.append(self.tickets.pop(key))
                    self._stats(ticket.target)["state_prefetch_dropped"] += 1
            self.ready_sources = {s for s in self.ready_sources if s >= int(target)}
        self.release(removed)

    def drain(self, *, close=False):
        started = time.monotonic_ns()
        with self.cv:
            self.paused += 1
            while self.active:
                self.cv.wait()
            tickets = list(self.tickets.values()) + self.deferred_releases
            self.tickets.clear()
            self.deferred_releases = []
            # Drain is a barrier: do not immediately refill discarded tickets.
            for req in self.requests.values():
                req.pending = iter(())
            if close:
                self.stopping = True
                self.requests.clear()
                self.ready_sources.clear()
            self.cv.notify_all()
        first_error = None
        try:
            try:
                self.release(tickets)
            except BaseException as error:
                first_error = error
            # Factory is lazy; inspect an existing decoder only.
            decoder = getattr(self.decoder, "existing", lambda: None)()
            if decoder is not None:
                decoder.drain()
        except BaseException as error:
            if first_error is None:
                first_error = error
        finally:
            elapsed = (time.monotonic_ns() - started) / 1e6
            with self.cv:
                for target in self.metrics:
                    self._stats(target)["state_prefetch_drain_count"] += 1
                    self._stats(target)["state_prefetch_drain_wait_ms"] += elapsed
                self.paused -= 1
                self.cv.notify_all()
            if close:
                self.thread.join()
        if first_error is not None:
            raise first_error

    def snapshot(self, target=None):
        with self.cv:
            if target is None:
                return {t: dict(s) for t, s in self.metrics.items()}
            return dict(self._stats(target))

    def drain_events(self):
        with self.cv:
            events, self.events = self.events, []
            return events
