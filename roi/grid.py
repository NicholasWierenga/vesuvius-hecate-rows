"""Select whole, original Plan batches for one or more half-open XY boxes."""

from heapq import merge
from itertools import groupby


def validate_boxes(plan, boxes):
    """Return the original tuple of (x0, y0, x1, y1) tuples or raise ValueError."""
    _, height, width = plan.shape
    if type(boxes) is not tuple or not boxes:
        raise ValueError("expected a nonempty tuple of boxes")
    for i, box in enumerate(boxes):
        if (type(box) is not tuple or len(box) != 4
                or any(type(v) is not int for v in box)):
            raise ValueError(f"box {i} must be a tuple of four integers")
        x0, y0, x1, y1 = box
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise ValueError(f"box {i} must be nonempty and inside the image")
    return boxes


class _Axis:
    def __init__(self, size, side, step):
        self.side = side
        self.step = step
        self.last = max(0, size - side)
        self.count = 1 + (self.last + step - 1) // step

    def origin(self, i):
        return min(self.last, i * self.step)

    def hits(self, lo, hi):
        # lo - side < origin < hi. The final start can be shifted left
        # of its stride multiple, so include it whenever hi exceeds last.
        first = max(0, (lo - self.side) // self.step + 1)
        stop = self.count if hi > self.last else (hi + self.step - 1) // self.step
        return range(first, stop)


def _layout(plan):
    z, height, width = plan.shape
    p, s, b = plan.side, plan.step, plan.batch
    if any(type(n) is not int or n < 1 for n in (z, height, width, p, s, b)) or s > p:
        raise ValueError("need positive integer dimensions, side, stride and batch with stride <= side")
    return _Axis(height, p, s), _Axis(width, p, s), b


def counts(plan):
    """Return (positions, batches) for the entire grid before any data checks."""
    rows, cols, batch = _layout(plan)
    total = rows.count * cols.count
    return total, (total + batch - 1) // batch


def _hits(rows, cols, box, recipient):
    x0, y0, x1, y1 = box
    xs = cols.hits(x0, x1)
    for y in rows.hits(y0, y1):
        base = y * cols.count
        for x in xs:
            yield base + x, recipient


def _batches(rows, cols, batch, hits):
    total = rows.count * cols.count
    for index, records in groupby(hits, key=lambda hit: hit[0] // batch):
        start = index * batch
        stop = min(total, start + batch)
        recipients = [[] for _ in range(stop - start)]
        for rank, recipient in records:
            recipients[rank - start].append(recipient)
        origins = []
        for rank in range(start, stop):
            y, x = divmod(rank, cols.count)
            origins.append((rows.origin(y), cols.origin(x)))
        yield index, tuple(origins), tuple(map(tuple, recipients))


def groups(plan, boxes):
    """Iterate (global batch index, original YX origins, recipient IDs per slot).

    Validate immediately. Each touched batch appears once in Plan.groups order.
    An empty recipient tuple denotes a companion which still belongs in the
    original batch. Recipients use zero-based input order, including duplicates.
    """
    rows, cols, batch = _layout(plan)
    validate_boxes(plan, boxes)
    # Each stream is sorted by global rank. Ties merge in recipient order.
    streams = (_hits(rows, cols, box, i) for i, box in enumerate(boxes))
    return _batches(rows, cols, batch, merge(*streams))
