"""Opt-in host timing for one distributed worker. No torch import or device sync."""
import ctypes
import gc
import itertools
import os
from pathlib import Path
import resource
import struct
import threading
import time

# Reserve space separately so bursts of slow calls cannot evict step totals.
_SUM = struct.Struct("<IIiiiIQQQqqqq")
_SPAN = struct.Struct("<IIiiiQQqq")
active = None


class _Records:
    def __init__(self, layout, capacity):
        self.layout = layout
        self.buffer = bytearray(capacity // layout.size * layout.size)
        self.offsets = itertools.count(0, layout.size)
        self.used = self.dropped = 0

    def put(self, *values):
        offset = next(self.offsets)
        if offset >= len(self.buffer):
            self.dropped += 1
            return
        self.layout.pack_into(self.buffer, offset, *values)
        self.used = max(self.used, offset + self.layout.size)

    def rows(self):
        return self.layout.iter_unpack(memoryview(self.buffer)[:self.used])


class _Thread:
    def __init__(self):
        self.tid = threading.get_native_id()
        self.step = -1
        self.rows = {}
        self.sample = 0

    def commit(self, records):
        for (name, origin, target), values in self.rows.items():
            records.put(self.tid, name, self.step, origin, target, *values)
        self.rows.clear()


def _dump(path, header, rows):
    """Bounded conversion and unbuffered writes. Measure durability separately."""
    encode = write = total = calls = peak = 0
    with path.open("xb", buffering=0) as stream:
        source = itertools.chain((header,), rows)
        while True:
            t = time.monotonic_ns()
            chunk = "".join("\t".join(map(str, row)) + "\n"
                            for row in itertools.islice(source, 1024)).encode("utf8")
            encode += time.monotonic_ns() - t
            if not chunk:
                break
            total += len(chunk)
            t = time.monotonic_ns()
            view = memoryview(chunk)
            while view:
                count = stream.write(view)
                if not count:
                    raise OSError("short scaling diagnostic write")
                calls += 1
                view = view[count:]
            duration = time.monotonic_ns() - t
            write += duration
            peak = max(peak, duration)
        t = time.monotonic_ns()
        stream.flush()
        f = time.monotonic_ns()
        os.fsync(stream.fileno())
        s = time.monotonic_ns()
    return total, calls, encode, write, peak, f - t, s - f, time.monotonic_ns() - s


class ScalingDiagnostics:
    """All timestamps are host CLOCK_MONOTONIC. Iterations are camera indices."""

    def __init__(self, folder, rank, batch, budget=56 << 20):
        t = time.monotonic_ns()
        if budget < 4096 or budget > 56 << 20:
            raise ValueError("diagnostic buffer size out of range")
        self.folder, self.rank, self.batch = Path(folder), rank, batch
        self.step = 0
        self.local = threading.local()
        self.threads = []
        self.names = {}
        self.codes = itertools.count(3)
        self.summary = _Records(_SUM, budget // 4)
        self.detail = _Records(_SPAN, budget * 3 // 4)
        self.gc_start = None
        self.page_steps = {}
        self.pages = []
        self.init_ns = time.monotonic_ns() - t
        self.closed = False

    def thread(self):
        state = getattr(self.local, "state", None)
        if state is None:
            self.local.state = state = _Thread()
            self.threads.append(state)
        return state

    def add(self, name, start, end, *, size=0, items=0, origin=-1, target=-1,
            span=False, cpu_ns=0, voluntary=0, involuntary=0):
        # Registration is process-local. IDs are assigned before any blocking call.
        code = self.names.get(name)
        if code is None:
            code = self.names.setdefault(name, next(self.codes))
        thread = self.thread()
        step = self.step
        if thread.step != step:
            thread.commit(self.summary)
            thread.step = step
        origin = origin if origin is not None else -1
        target = target if target is not None else -1
        key = (code, origin, target)
        row = thread.rows.get(key)
        if row is None:
            thread.rows[key] = row = [0] * 8
        elapsed = end - start
        row[0] += 1
        row[1] += elapsed
        row[2] = max(elapsed, row[2])
        row[3] += cpu_ns
        row[4] += size
        row[5] += items
        row[6] += voluntary
        row[7] += involuntary
        if span or elapsed >= 1_000_000:
            self.detail.put(thread.tid, code, step, origin, target, start, end, size, items)

    def _gc(self, phase, info):
        if phase == "start":
            self.gc_start = time.monotonic_ns()
        elif self.gc_start is not None:
            # GC may interrupt a dict flush. Never re-enter the per-thread maps.
            self.detail.put(threading.get_native_id(), self.gc_codes[info["generation"]],
                            self.step, -1, -1, self.gc_start, time.monotonic_ns(),
                            0, info["collected"])
            self.gc_start = None

    def sample_pages(self, kind, tensor):
        if not self.step or self.step % 100 or self.page_steps.get(kind) == self.step:
            return
        self.page_steps[kind] = self.step
        start = time.monotonic_ns()
        try:
            base, length = tensor.data_ptr(), tensor.numel() * tensor.element_size()
            if not length:
                return
            page = os.sysconf("SC_PAGE_SIZE")
            addresses = sorted({(base + i * (length - 1) // 7) // page * page
                                for i in range(8)})
            count = len(addresses)
            ptrs = (ctypes.c_void_p * count)(*addresses)
            nodes = (ctypes.c_int * count)()
            query = ctypes.CDLL("libnuma.so.1", use_errno=True).numa_move_pages
            # A NULL nodes argument queries placement without moving any pages.
            if query(0, count, ptrs, None, nodes, 0) < 0:
                raise OSError(ctypes.get_errno(), "move_pages")
            for node in nodes:
                self.pages.append((self.step, kind, node if node >= 0 else "", max(0, -node)))
        except (AttributeError, OSError, RuntimeError) as exc:
            self.pages.append((self.step, kind, "", getattr(exc, "errno", None) or -1))
        finally:
            self.add("diag.page_query", start, time.monotonic_ns())

    def stop(self):
        global active
        if active is self:
            active = None
        if self._gc in gc.callbacks:
            gc.callbacks.remove(self._gc)

    def finish(self):
        self.stop()
        if self.closed:
            return
        self.closed = True
        start = time.monotonic_ns()
        cpu = time.thread_time_ns()
        for thread in self.threads:
            thread.commit(self.summary)
        names = {code: name for name, code in self.names.items()}

        def rows(buffer):
            for tid, code, *fields in buffer.rows():
                yield self.rank, tid, names[code], *fields

        prefix = ("rank", "tid", "operation", "step", "origin_iteration", "target_iteration")
        outputs = (
            ("summary", prefix + ("calls", "total_ns", "max_ns", "cpu_ns", "bytes",
                                  "items", "voluntary", "involuntary"), rows(self.summary)),
            ("spans", prefix + ("start_ns", "end_ns", "bytes", "items"), rows(self.detail)),
            ("pages", ("step", "kind", "node", "errno"), self.pages),
        )
        stats = []
        for kind, header, data in outputs:
            path = self.folder / f"scaling_{kind}_rank{self.rank}.tsv"
            stats.append((kind, *_dump(path, header, data)))
        end = time.monotonic_ns()
        meta = (start, end, time.thread_time_ns() - cpu, self.init_ns,
                self.summary.used, self.detail.used, self.summary.dropped, self.detail.dropped)
        _dump(self.folder / f"scaling_cost_rank{self.rank}.tsv",
              ("file", "bytes", "writes", "encode_ns", "write_ns", "max_write_ns",
               "flush_ns", "fsync_ns", "close_ns", "start_ns", "end_ns", "cpu_ns",
               "init_ns", "summary_bytes", "detail_bytes", "lost_summary", "lost_detail"),
              ((*row, *meta) for row in stats))


def enable(folder, rank, batch, **options):
    global active
    if active is not None:
        raise RuntimeError("scaling diagnostics already active")
    collector = ScalingDiagnostics(folder, rank, batch, **options)
    collector.gc_codes = [collector.names.setdefault(f"gc.gen{i}", i) for i in range(3)]
    gc.callbacks.append(collector._gc)
    active = collector
    return collector


def start():
    return time.monotonic_ns() if active is not None else 0


def end(name, started, **fields):
    collector = active
    if started and collector is not None:
        collector.add(name, started, time.monotonic_ns(), **fields)


def sampled():
    if active is None:
        return False
    thread = active.thread()
    thread.sample += 1
    return thread.sample % 64 == 1


def cpu_stamp():
    usage = (resource.getrusage(resource.RUSAGE_THREAD)
             if hasattr(resource, "RUSAGE_THREAD") else None)
    return (time.monotonic_ns(), time.thread_time_ns(),
            usage.ru_nvcsw if usage else 0, usage.ru_nivcsw if usage else 0)


def phase_end(name, previous):
    current = cpu_stamp()
    if active is not None and previous is not None:
        active.add(name, previous[0], current[0], cpu_ns=current[1] - previous[1],
                   voluntary=current[2] - previous[2], involuntary=current[3] - previous[3],
                   span=True)
    return current


class _LockSpan:
    def __init__(self, lock, name):
        self.lock, self.name = lock, name

    def __enter__(self):
        self.started = time.monotonic_ns()
        result = self.lock.__enter__()
        self.acquired = time.monotonic_ns()
        return result

    def __exit__(self, *exc):
        result = self.lock.__exit__(*exc)
        now = time.monotonic_ns()
        if active is not None:
            active.add(self.name + ".wait", self.started, self.acquired)
            active.add(self.name + ".hold", self.acquired, now, span=True)
        return result


def lock(obj, name):
    return _LockSpan(obj, name) if active is not None else obj
