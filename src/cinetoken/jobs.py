"""Keep the machine usable while agents edit (owner request 2026-12-09: "don't eat all my memory").

Measured on the owner's 16 GB Mac: one 9:16 Short render peaks at ~1.5 GB, almost all of it parallel ffmpeg
workers (~340 MB each). The blow-ups came from several renders at once (scheduled tasks + a live session).

heavy(what)  machine-wide slots for render / qa / ingest (default 1, CINETOKEN_JOBS=n): a second ct process
             waits for the first instead of stacking on top of it. Re-entrant within one process.
workers()    parallel segment workers from the memory that is actually free (CINETOKEN_WORKERS=n overrides).
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

PER_WORKER_GB = 0.5   # measured ~0.34 GB per ffmpeg segment worker, plus headroom
RESERVE_GB = 2.0      # always leave this much for the owner's apps
MAX_WORKERS = 6

_held = threading.local()


def _env_int(name: str, default: int) -> int:
    try:
        return max(1, int(os.environ.get(name, "")))
    except ValueError:
        return default


def available_gb() -> float | None:
    """Memory the OS can hand out now (free + reclaimable), in GB; None when unknown."""
    try:
        if sys.platform == "darwin":
            out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5).stdout
            page = int(out.split("page size of ")[1].split()[0])
            v = {k.strip(): int(x.strip().rstrip(".")) for k, _, x in (ln.partition(":") for ln in out.splitlines()[1:]) if x.strip().rstrip(".").isdigit()}
            pages = v.get("Pages free", 0) + v.get("Pages inactive", 0) + v.get("Pages speculative", 0) + v.get("Pages purgeable", 0)
            return pages * page / 1e9
        if sys.platform.startswith("linux"):
            for ln in Path("/proc/meminfo").read_text().splitlines():
                if ln.startswith("MemAvailable:"):
                    return int(ln.split()[1]) * 1024 / 1e9
        if os.name == "nt":
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = MS()
            m.dwLength = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return m.ullAvailPhys / 1e9
    except Exception:
        return None
    return None


def workers(avail: float | None = None) -> int:
    if os.environ.get("CINETOKEN_WORKERS"):
        return _env_int("CINETOKEN_WORKERS", 1)
    by_cpu = max(1, min(MAX_WORKERS, (os.cpu_count() or 4) // 2))
    avail = available_gb() if avail is None else avail
    if avail is None:
        return by_cpu
    by_mem = int((avail - RESERVE_GB) / PER_WORKER_GB)
    return max(1, min(by_cpu, by_mem))


_niced = False


def nice(step: int = 5) -> None:
    """Lower this process's CPU priority once (children such as ffmpeg inherit it); no-op where unsupported."""
    global _niced
    if _niced or not hasattr(os, "nice") or os.environ.get("CINETOKEN_NICE") == "0":
        return
    try:
        os.nice(step)
    except OSError:
        pass
    _niced = True


def _lock_dir() -> Path:
    from .project import home

    d = home() / "locks"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _try_lock(fh) -> bool:
    try:
        if os.name == "nt":
            import msvcrt

            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def _unlock(fh) -> None:
    try:
        if os.name == "nt":
            import msvcrt

            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass


def _holders(d: Path) -> str:
    """Who holds the heavy slots, for the waiting message; a sidecar being rewritten right now is skipped."""
    out = []
    for p in sorted(d.glob("heavy.*.who")):
        try:
            t = p.read_text().strip()
        except OSError:
            continue
        if t:
            out.append(t)
    return "; ".join(out)


@contextmanager
def heavy(what: str, log=print, poll: float = 2.0):
    """Hold one of the machine's heavy-job slots for the duration of the block (FIFO-ish, polls)."""
    if getattr(_held, "depth", 0):
        _held.depth += 1
        try:
            yield
        finally:
            _held.depth -= 1
        return
    slots = _env_int("CINETOKEN_JOBS", 1)
    d = _lock_dir()
    fh, told, t0 = None, False, time.time()
    while fh is None:
        for i in range(slots):
            f = open(d / f"heavy.{i}.lock", "a+")
            if _try_lock(f):
                # who holds the slot goes in a sidecar file: Windows locks are mandatory, so other
                # processes cannot read the locked .lock file itself
                who = d / f"heavy.{i}.who"
                who.write_text(f"{os.getpid()} {what} {time.strftime('%H:%M:%S')}\n")
                fh = f
                break
            f.close()
        if fh is None:
            if not told:
                holders = _holders(d)
                log(f"waiting for another ct job to finish ({holders or 'busy'}); CINETOKEN_JOBS={slots}")
                told = True
            time.sleep(poll)
    if told:
        log(f"  got the slot after {time.time() - t0:.0f}s")
    _held.depth = 1
    try:
        yield
    finally:
        _held.depth = 0
        (Path(fh.name).with_suffix(".who")).unlink(missing_ok=True)
        _unlock(fh)
        fh.close()
