"""Whole-file measurements shared by the checks of one `ct qa` run (decode once, share, prefetch in parallel).

Several checks read the same render: V1 and B1 both decode every frame at 32x18, T1 and B1 both run the EBU R128
scanner, B1 extracts one frame a second for Vision while R4 and B1 decode the soundtrack. Inside `session()` a
function wrapped with `@memo` runs once per (file identity, arguments) and every caller gets that one result; a
second caller that arrives while the first is still running waits for it instead of starting its own ffmpeg.
`prefetch()` starts those passes on a few threads up front, so the decodes run while demucs (C3/C4) holds the GPU.

Outside a session nothing is cached: `ct bench`, `ct render --verify` and the tests behave exactly as before.
File identity is (resolved path, size, mtime): a re-rendered file is a new key, never a stale hit.
"""

from __future__ import annotations

import functools
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

_lock = threading.Lock()
_memo: dict[tuple, Future] | None = None  # None: no session open, calls go straight through
_depth = 0


def file_key(path: str | Path) -> tuple:
    p = Path(path).resolve()
    st = p.stat()
    return (str(p), st.st_size, st.st_mtime_ns)


@contextmanager
def session():
    """Enable sharing for the block (re-entrant); everything is dropped at the end, so a long-lived process (the
    MCP server) does not keep a long video's frames in memory after the run."""
    global _memo, _depth
    with _lock:
        _depth += 1
        if _memo is None:
            _memo = {}
    try:
        yield
    finally:
        with _lock:
            _depth -= 1
            if _depth == 0:
                _memo = None


def active() -> bool:
    return _memo is not None


def memo(fn):
    """Share fn(path, *args) inside a session. Results must be treated as read-only by every caller."""

    @functools.wraps(fn)
    def wrap(path, *a, **kw):
        if _memo is None:
            return fn(path, *a, **kw)
        try:
            key = (fn.__module__, fn.__qualname__, file_key(path), a, tuple(sorted(kw.items())))
        except OSError:
            return fn(path, *a, **kw)
        with _lock:
            table = _memo
            if table is None:
                return fn(path, *a, **kw)
            fut = table.get(key)
            owner = fut is None
            if owner:
                fut = Future()
                table[key] = fut
        if owner:
            try:
                fut.set_result(fn(path, *a, **kw))
            except BaseException as e:
                with _lock:
                    table.pop(key, None)  # a failure is not remembered: the next caller tries again
                fut.set_exception(e)
                raise
        return fut.result()

    wrap.uncached = fn
    return wrap


@contextmanager
def prefetch(calls: list[tuple], workers: int = 3):
    """Run memoized calls [(fn, path, *args), ...] in the background for the block. Errors are not raised here:
    the check that needs the value calls the function itself and gets the error (or a retry) there."""
    if not calls or _memo is None:
        yield
        return
    pool = ThreadPoolExecutor(max_workers=max(1, min(workers, len(calls))), thread_name_prefix="ct-prefetch")
    try:
        for fn, *args in calls:
            pool.submit(_quiet, fn, *args)
        yield
    finally:
        pool.shutdown(wait=True, cancel_futures=True)  # unneeded work never starts; a running pass finishes


def _quiet(fn, *args):
    try:
        fn(*args)
    except Exception:
        pass
