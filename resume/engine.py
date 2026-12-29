# SPDX-License-Identifier: MIT
"""Resume one trusted, stationary, independently registered paired export.

The caller binds the source, evaluator and full numerical recipe to the
registration. The interruption boundary is a closed strip. This assumes
cooperating writers and does not protect against loss of the filesystem.
"""
from contextlib import ExitStack, contextmanager
import json
import os
from pathlib import Path
import stat

import numpy as np

from .finalize import finalize
from .journal import Journal
from .replay import replay


_STRIP = 256


def _lock_link(info):
    return (stat.S_ISLNK(info.st_mode) or
            getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def _lock_target(value):
    path = Path(value)
    if not path.is_absolute() or not path.name or ".." in path.parts or str(path).startswith(("//", "\\\\")):
        raise ValueError("choose an absolute local directory without '..'")
    if os.name == "nt" and any(":" in p or p.endswith((" ", ".")) for p in path.parts[1:]):
        raise ValueError("ambiguous local directory name")
    for parent in reversed(path.parents):
        info = parent.lstat()
        if _lock_link(info) or not stat.S_ISDIR(info.st_mode):
            raise ValueError("expected ordinary local parent directories")
    try:
        info = path.lstat()
    except FileNotFoundError:
        target = path.parent.resolve(strict=True) / path.name
    else:
        if _lock_link(info) or not stat.S_ISDIR(info.st_mode):
            raise ValueError("expected an ordinary job directory")
        # Expand an existing Windows short-name alias before deriving its lock.
        target = path.resolve(strict=True)
    name = target.name.casefold()
    if name.startswith(".hecate-rows-") and name.endswith(".lock"):
        raise ValueError("reserved job lock name")
    return target


def _check_lock_file(info):
    if (_lock_link(info) or not stat.S_ISREG(info.st_mode)
            or info.st_nlink != 1 or info.st_size != 0):
        raise ValueError("expected a private empty regular lock file")


@contextmanager
def _exclusive(work, out):
    """Reserve both names on a trusted stationary local filesystem.

    Empty sibling lock files persist. Only the open OS locks indicate ownership.
    Do not replace them or fork workers that retain the descriptors.
    """
    first, second = sorted((_lock_target(work), _lock_target(out)))
    if first == second or first in second.parents or second in first.parents:
        raise ValueError("job directories must be separate")
    flags = (os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
             | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0))
    with ExitStack() as held:
        for target in (first, second):
            path = target.with_name(".hecate-rows-" + target.name + ".lock")
            try:
                _check_lock_file(path.lstat())
            except FileNotFoundError:
                pass
            fd = os.open(path, flags, 0o600)
            held.callback(os.close, fd)
            opened = os.fstat(fd)
            _check_lock_file(opened)
            try:
                if os.name == "nt":
                    import msvcrt
                    # Byte zero may be locked beyond EOF. No marker write.
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise BlockingIOError("job lock busy or unavailable") from exc
            current = path.lstat()
            _check_lock_file(current)
            if not os.path.samestat(opened, current):
                raise ValueError("job lock changed while opening")
        yield


def _recheck_or_block(work, before_finalize):
    """Under both locks, withhold all strips on a failed final identity check.

    The guard rejects any extra entry alongside rows-v1. Keep this marker and
    all strips. A crash before marker creation or a restored transient change
    cannot be detected here. The source must stay stationary throughout.
    """
    try:
        if before_finalize() is not None:
            raise ValueError("unexpected identity check result")
    except Exception:
        try:
            with (work / "IDENTITY-CHANGED").open("xb"):
                pass
        except OSError:
            raise RuntimeError("Identity check failed and the block marker could not be "
                               "confirmed. Never reuse this workspace.") from None
        raise ValueError("Identity check failed. Keep the blocked workspace untouched "
                         "and use a new one.") from None


def _work_guard(work, out):
    """Recheck names under both locks. Never adopt a previous destination."""
    _lock_target(out)
    if os.path.lexists(out):
        raise FileExistsError("destination is occupied")
    _lock_target(work)
    try:
        info = work.lstat()
    except FileNotFoundError:
        return None
    if os.path.lexists(work / "IDENTITY-CHANGED"):
        raise ValueError("identity recheck failed earlier. Keep this workspace private and retired.")
    if any(item.name != "rows-v1" for item in work.iterdir()):
        raise ValueError("use a dedicated journal directory")
    return info


def _schedule(job, start):
    """Count ignorable complete batches on the original clamped lattice."""
    _, height, width = job.shape
    step, side, batch = job.step, job.side, job.batch

    def count(size):
        return 1 + (max(0, size - side) + step - 1) // step

    nx = count(width)
    total = nx * count(height)
    groups = (total + batch - 1) // batch
    # Before the terminal boundary the clamped last row always contributes.
    retired = nx * (0 if start < side else 1 + (start - side) // step)
    skipped = groups if start == height else retired // batch
    omitted = min(total, skipped * batch)
    return total, groups, skipped, omitted


def _check_stats(job, start, stats):
    total, groups, skipped, omitted = _schedule(job, start)
    for key in ("total", "active", "calls", "groupsSkipped", "windowsSkipped"):
        if type(stats.get(key)) is not int or stats[key] < 0:
            raise ValueError("missing or invalid replay counters")
    calls, active = stats["calls"], stats["active"]
    if (stats["groupsSkipped"] != skipped or stats["windowsSkipped"] != omitted
            or stats["total"] != total - omitted or calls > groups - skipped
            or not calls <= active <= min(stats["total"], calls * job.batch)):
        raise ValueError("replay counters disagree with the full plan")
    json.dumps(stats, allow_nan=False)


def _consume(journal, job, volume, window, evaluate, after_commit):
    start = journal.start
    _, height, width = job.shape
    lo, hi = job.span
    if type(start) is not int or not 0 <= start <= height or (start < height and start % _STRIP):
        raise ValueError("invalid committed boundary")
    if start == height:
        total, groups, _, _ = _schedule(job, start)
        stats = dict(total=0, active=0, calls=0, groupsSkipped=groups, windowsSkipped=total,
                     stripes_read=0, evaluated_chunks=0, accumulator_bytes=0, pending_bytes=0)
        return dict(start=start, stop=height, commits=0, replay=stats)

    top = y = start
    x = commits = 0
    stats = {}

    def write3(z, row, col, planes):
        nonlocal x
        size = min(_STRIP, width - x)
        shape = (hi - lo, min(_STRIP, height - top), size)
        if (y != top or top >= height or size <= 0 or (z, row, col) != (lo, top, x)
                or planes.shape != shape or planes.dtype != np.uint8):
            raise ValueError("unexpected volume slab or order")
        journal.write3(z, row, col, planes)
        x += size

    def seal():
        nonlocal top, x, commits
        if journal.start != top or y != min(top + _STRIP, height) or x != width:
            raise ValueError("incomplete strip")
        journal.commit()
        if type(journal.start) is not int or journal.start != y:
            raise ValueError("journal did not commit the expected rows")
        top, x = y, 0
        commits += 1
        if after_commit is not None:
            after_commit(y)

    for row in replay(job, volume, window, evaluate, write3, stats, start=start):
        if y >= height or x != width or row.shape != (width,) or row.dtype != np.uint8:
            raise ValueError("unexpected map row or missing volume slab")
        journal.write2(row)
        y += 1
        if y < height and y % _STRIP == 0:
            seal()
    # An apparent last row is insufficient. Exhaustion can still raise or
    # reveal a short stream, a surplus row or inconsistent final counters.
    if y != height:
        raise ValueError("short replay")
    _check_stats(job, start, stats)
    seal()
    return dict(start=start, stop=height, commits=commits, replay=stats)


def export(job, volume, window, evaluate, write_png, sidecar, attrs, registration,
           work, out, *, after_commit=None):
    """Return per-invocation replay counters and the verified finalizer report."""
    return _export(job, volume, window, evaluate, write_png, sidecar, attrs, registration,
                   work, out, after_commit=after_commit)


def _export(job, volume, window, evaluate, write_png, sidecar, attrs, registration,
            work, out, *, after_commit=None, before_finalize=None):
    if type(registration) is not dict or not registration:
        raise ValueError("a trusted registration is required")
    json.dumps(registration, allow_nan=False, sort_keys=True)
    if any(fn is not None and not callable(fn) for fn in (after_commit, before_finalize)):
        raise TypeError("invalid checkpoint or verification callback")
    work, out = Path(work), Path(out)
    with _exclusive(work, out):
        if _work_guard(work, out) is None:
            work.mkdir(mode=0o700)
        original = work.lstat()
        journal = Journal(work, registration, job.shape, job.span)
        result = _consume(journal, job, volume, window, evaluate, after_commit)
        if before_finalize is not None:
            _recheck_or_block(work, before_finalize)
        current = _work_guard(work, out)
        if (current is None or not os.path.samestat(original, current)
                or journal.start != job.shape[1]):
            raise ValueError("workspace changed or journal incomplete")
        report = finalize(journal, out, job, sidecar, attrs, write_png)
        if (not isinstance(report, dict) or report.get("rows") != job.shape[1]
                or any(type(report.get(k)) is not int or report[k] < 0
                       for k in ("rows", "chunk_files", "encoded_bytes"))):
            raise ValueError("invalid finalization report")
        info = out.lstat()
        if _lock_link(info) or not stat.S_ISDIR(info.st_mode):
            raise ValueError("missing final bundle")
        result["finalize"] = report
        json.dumps(result, allow_nan=False)
        return result
