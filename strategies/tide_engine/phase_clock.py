"""Exclusive host timing. Nested phases suspend their parent's accounting."""
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from functools import wraps
import time
from utils import scaling_diag

_CURRENT = ContextVar('tide_phase_clock', default=None)


class PhaseClock:
    def __init__(self, capture_spans=False):
        self.start_ns = time.perf_counter_ns()
        self._last_ns = self.start_ns
        self._stack = []
        self._main_phase = None
        self._activation_token = None
        self._exclusive_ns = {}
        self._untracked_ns = 0
        self.capture_spans = capture_spans
        self.spans = []
        self.total_ms = None
        self.untracked_ms = None
        self._thread_stamp = scaling_diag.cpu_stamp() if scaling_diag.active is not None else None

    def _account(self, now):
        name = self._stack[-1] if self._stack else self._main_phase
        if self._thread_stamp is not None:
            self._thread_stamp = scaling_diag.phase_end(name or 'wall_untracked_ms', self._thread_stamp)
        duration = now - self._last_ns
        if name is None:
            self._untracked_ns += duration
        else:
            self._exclusive_ns[name] = self._exclusive_ns.get(name, 0) + duration
        if self.capture_spans and duration:
            self.spans.append((name or 'wall_untracked_ms', self._last_ns, now))
        self._last_ns = now

    @property
    def exclusive_ms(self):
        return {name: ns / 1e6 for name, ns in self._exclusive_ns.items()}

    def __enter__(self):
        self._activation_token = _CURRENT.set(self)
        return self

    def __exit__(self, *exc):
        _CURRENT.reset(self._activation_token)
        self._activation_token = None

    def mark(self, name):
        """Start a sequential main-loop phase without reindenting its body."""
        if self.total_ms is not None or self._stack:
            raise RuntimeError('Cannot mark a finished clock or a nested phase')
        self._account(time.perf_counter_ns())
        self._main_phase = name

    @contextmanager
    def phase(self, name):
        if self.total_ms is not None:
            raise RuntimeError('PhaseClock is finished')
        self._account(time.perf_counter_ns())
        self._stack.append(name)
        token = _CURRENT.set(self)
        try:
            yield
        finally:
            self._account(time.perf_counter_ns())
            self._stack.pop()
            _CURRENT.reset(token)

    def finish(self):
        if self._stack:
            raise RuntimeError('Cannot finish inside an active phase')
        if self.total_ms is None:
            now = time.perf_counter_ns()
            self._account(now)
            self.total_ms = (now - self.start_ns) / 1e6
            self.untracked_ms = self._untracked_ns / 1e6
        return {**self.exclusive_ms, 'wall_untracked_ms': self.untracked_ms,
                'step_total_wall_ms': self.total_ms}


def phase(name, clock=None):
    clock = clock if clock is not None else _CURRENT.get()
    return clock.phase(name) if clock is not None else nullcontext()


def timed_phase(name):
    def decorate(function):
        @wraps(function)
        def timed(*args, **kwargs):
            with phase(name, kwargs.get('phase_clock')):
                return function(*args, **kwargs)
        return timed
    return decorate
