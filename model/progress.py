"""Progress of a long operation, reported from deep inside the services and the repository.

The loading screen runs an operation in a worker thread and installs a reporter for that
thread (``reporting``). The code doing the work calls ``report(completed, total)`` or
``advance()`` without a callback being passed through every layer; with no reporter installed
(operations run directly, tests) every call does nothing.

Progress is a fraction of the whole operation. ``span``/``stage`` narrow the part of the bar
that the work inside them fills, so nested loops add up instead of restarting the bar:

    for index, source_id in enumerate(source_ids):
        with progress.stage(index, len(source_ids)):
            merge_one(source_id)          # its per-image reports fill 1/len(source_ids) of the bar
"""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager

# Reports of the same status closer together than this are dropped (per-image loops would
# otherwise flood the window with thousands of updates per second).
MIN_INTERVAL_S = 0.05

_local = threading.local()


class _Reporter:
    def __init__(self, callback) -> None:
        self.callback = callback
        self.ranges: list[tuple[float, float]] = [(0.0, 1.0)]
        self.counters: list[list[int]] = []
        self.last_emit = 0.0
        self.last_status: str | None = None


def _reporter() -> _Reporter | None:
    return getattr(_local, "reporter", None)


@contextmanager
def reporting(callback):
    """Send progress reported by this thread to ``callback(fraction, counter, status, details)``.

    ``fraction`` is 0-1 for the whole operation, ``counter`` a text such as ``"120 / 800"``;
    ``status``/``details`` are ``None`` when the report does not change them.
    """
    previous = _reporter()
    _local.reporter = _Reporter(callback)
    try:
        yield
    finally:
        _local.reporter = previous


def active() -> bool:
    return _reporter() is not None


def report(completed: float, total: float, *, status: str | None = None, details: str | None = None) -> None:
    """``completed`` of ``total`` steps of the current part of the operation are done."""
    reporter = _reporter()
    if reporter is None:
        return
    safe_total = max(1.0, float(total))
    safe_completed = max(0.0, min(float(completed), safe_total))
    now = time.monotonic()
    is_edge = safe_completed <= 0 or safe_completed >= safe_total
    status_changed = status is not None and status != reporter.last_status
    if not is_edge and not status_changed and now - reporter.last_emit < MIN_INTERVAL_S:
        return
    reporter.last_emit = now
    if status is not None:
        reporter.last_status = status
    low, high = reporter.ranges[-1]
    fraction = low + (high - low) * safe_completed / safe_total
    counter = f"{int(safe_completed)} / {int(safe_total)}"
    reporter.callback(fraction, counter, status, details)


@contextmanager
def span(start: float, end: float):
    """Progress reported inside fills the ``start``-``end`` part (0-1) of the current range."""
    reporter = _reporter()
    if reporter is None:
        yield
        return
    low, high = reporter.ranges[-1]
    start = max(0.0, min(1.0, float(start)))
    end = max(start, min(1.0, float(end)))
    reporter.ranges.append((low + (high - low) * start, low + (high - low) * end))
    try:
        yield
    finally:
        reporter.ranges.pop()


def stage(index: int, count: int):
    """Progress reported inside fills the ``index``-th of ``count`` equal parts of the current range."""
    safe_count = max(1, int(count))
    safe_index = max(0, min(int(index), safe_count - 1))
    return span(safe_index / safe_count, (safe_index + 1) / safe_count)


@contextmanager
def counter(total: int, *, status: str | None = None):
    """Count ``advance()`` calls made inside (e.g. by a helper called once per item) as ``total`` steps."""
    reporter = _reporter()
    if reporter is None:
        yield
        return
    reporter.counters.append([0, max(1, int(total))])
    report(0, total, status=status)
    try:
        yield
    finally:
        reporter.counters.pop()


def advance(details: str | None = None) -> None:
    """One step of the innermost ``counter`` is done."""
    reporter = _reporter()
    if reporter is None or not reporter.counters:
        return
    state = reporter.counters[-1]
    state[0] += 1
    report(state[0], state[1], details=details)
