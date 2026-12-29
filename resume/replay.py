# SPDX-License-Identifier: MIT
"""Restart the public paired stream at a verified whole-stripe boundary.

The caller must verify prefix integrity, input and evaluator identity. Use the
original full Plan and a deterministic, stateless evaluator. As in stream_core,
the evaluator borrows the raw batch and write3 consumes each slab synchronously.
"""
import numpy as np

import stream_core as core


def _accumulate(band, y, x, start, weights, flat, deep):
    if y >= start:
        band.put(y, x, weights, flat, deep)
        return
    # This patch crosses the restart. Both supported patch sides divide
    # 256, so the first unfinished row lies at slot zero of the float ring.
    skip = start - y
    side = band.job.side
    width = min(side, band.w - x)
    dst = band.sums[:, :side - skip, x:x + width]
    dst[0] += weights[skip:, :width]
    if flat is not None:
        dst[1] += flat[skip:, :width]
        margin = band.job.margin
        dst[2:] += deep[margin:margin + band.length, skip:, :width]


def replay(job, volume, window, evaluate, write3, stats=None, *, start=0):
    """Yield owned rows [start,H) and emit depth tiles in global coordinates.

    Use zero, a committed stripe boundary, or H. Only exhaustion completes
    stats. Counts describe this invocation alone.
    """
    if (any(type(n) is not int or n < 1 for n in (*job.shape, job.batch, job.step))
            or type(job.reverse) is not bool):
        raise ValueError("expected plain integer geometry and a boolean reverse flag")
    _, h, w = job.shape
    p = job.side
    if type(start) is not int and not (isinstance(start, np.integer) and start.dtype.kind in "iu"):
        raise ValueError("start must be an integer row")
    start = int(start)
    if not 0 <= start <= h or (start != h and start % core.SIDE):
        raise ValueError("start must be a committed stripe boundary or the height")
    if tuple(volume.shape) != tuple(job.shape) or np.dtype(volume.dtype) != np.uint8:
        raise ValueError("expected the original uint8 ZYX source")
    if (not isinstance(window, np.ndarray) or window.shape != (p, p)
            or window.dtype != np.float32 or not np.isfinite(window).all()
            or not (window > 0).all()):
        raise ValueError("expected positive finite float32 patch weights")
    if core.SIDE % p or core.block_height(volume, job) < 1:
        raise ValueError("unsupported patch side or source chunk height")

    total = active = calls = skipped = retired = 0
    reader = band = None
    for group in job.groups():
        # Origins are nondecreasing in Y. A group is indivisible, even if
        # its first active window has already been committed.
        if min(h, group[-1][0] + p) <= start:
            skipped += 1
            retired += len(group)
            continue
        if reader is None:
            reader = core.Reader(job, volume)
            # Skip only whole input chunks preceding the earliest companion.
            first_y = group[0][0]
            reader.stop = first_y - first_y % reader.block
            band = core.Band(job, write3)
            band.front = start
            batch = np.empty((job.batch, job.depth, p, p), dtype=np.uint8)

        # No origin in this group can affect earlier rows. Seal them before
        # any new reads or evaluation. An exception in this next group then
        # cannot invalidate an already completed strip. A group straddling
        # the cut still has to run whole before that cut can be committed.
        if group[0][0] > band.front:
            yield from band.finish(group[0][0])

        positions = []
        slots = []
        for y, x in group:
            patch = batch[len(positions)]
            if min(h, w) < p:
                patch.fill(0)
            if reader.copy(y, x, patch):
                slots.append(len(positions))
                positions.append((y, x))
            else:
                slots.append(None)
        n = len(positions)
        if n:
            maps, stacks = evaluate(tuple(positions), batch[:n])
            if (maps.shape != (n, p, p) or stacks.shape != (n, job.depth, p, p)
                    or maps.dtype != np.float32 or stacks.dtype != np.float32):
                raise ValueError("incorrect weighted batch outputs")
            calls += 1
            active += n
        total += len(group)
        for (y, x), slot in zip(group, slots):
            if y + p <= start:
                continue
            if y > band.front:
                yield from band.finish(y)
            if slot is None:
                _accumulate(band, y, x, start, window, None, None)
            else:
                _accumulate(band, y, x, start, window, maps[slot], stacks[slot])
        if n:
            del maps, stacks

    if band is not None:
        yield from band.finish(h)
    elif start < h:
        raise ValueError("no group covers the unfinished rows")
    if stats is not None:
        stats.update(total=total, active=active, calls=calls,
                     groupsSkipped=skipped, windowsSkipped=retired,
                     stripes_read=0 if reader is None else reader.reads,
                     evaluated_chunks=0 if band is None else band.writes,
                     accumulator_bytes=0 if band is None else band.sums.nbytes,
                     pending_bytes=0 if band is None else band.pending.nbytes)
