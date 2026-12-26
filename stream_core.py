"""Ordered row streaming for paired surface probabilities, independent of the model."""
from collections import deque
from dataclasses import dataclass
from itertools import batched
import math

import numpy as np

SIDE = 256


@dataclass(frozen=True)
class Plan:
    shape: tuple
    spacing: float
    reverse: bool = False
    stride: int | None = None
    batch: int = 1

    def __post_init__(self):
        if not (math.isfinite(self.spacing) and abs(self.spacing/self.nominal-1) <= .02):
            raise ValueError("supply the actual isotropic spacing within 2% of the model")
        if len(self.shape) != 3 or min(self.shape) <= 0 or self.shape[0] < self.depth:
            raise ValueError("invalid ZYX dimensions or insufficient depth")
        if self.batch < 1 or not 1 <= self.step <= self.side:
            raise ValueError("invalid batch or stride")

    @property
    def nominal(self):
        return 2.4 if self.spacing < 6 else 9.6

    @property
    def depth(self):
        return 64 if self.nominal == 2.4 else 16

    @property
    def margin(self):
        return int(self.depth == 64)

    @property
    def side(self):
        return 4 * self.depth

    @property
    def step(self):
        return self.side // 2 if self.stride is None else self.stride

    @property
    def begin(self):
        spare = self.shape[0] - self.depth
        return (spare + int(self.reverse)) // 2

    @property
    def span(self):
        return self.begin + self.margin, self.begin + self.depth - self.margin

    def starts(self, size):
        delta = max(0, size - self.side)
        for n in range(1 + (delta + self.step - 1)//self.step):
            yield min(delta, n * self.step)

    def groups(self):
        _, h, w = self.shape
        return batched(((y, x) for y in self.starts(h) for x in self.starts(w)), self.batch)

    def payload(self, chunk_y):
        """Conservative working-array plan. Runtime, model, device, codec and allocator extra."""
        _, h, w = self.shape
        d, p = self.depth, self.side
        z = d - 2*self.margin
        return {
            "blend": 4 * (z+2) * min(h,p) * w,
            "pending": (z+1) * min(h,SIDE) * w,
            "input": d * min(h,p+2*(chunk_y-1)) * w,
            "batch_buffers": self.batch * p*p*(10*d+4),
            "quantize": (z+2)*min(h,p)*min(w,SIDE)*6,
        }


class Reader:
    """Retain exactly the input chunk rows still intersecting the current window."""
    def __init__(self, job, volume):
        self.job = job
        self.volume = volume
        self.block = block_height(volume, job)
        self.queue = deque()
        self.stop = 0
        self.reads = 0

    def copy(self, y, x, out):
        j = self.job
        _, h, w = j.shape
        last, right = min(h, y+j.side), min(w, x+j.side)
        while self.queue and self.queue[0][1] <= y:
            self.queue.popleft()
        while self.stop < last:
            start = self.stop
            self.stop = min(start + self.block, h)
            part = np.asarray(self.volume[j.begin:j.begin+j.depth, start:self.stop, :])
            if part.shape != (j.depth, self.stop-start, w) or part.dtype != np.uint8:
                raise ValueError("short or invalid source row")
            self.queue.append((start, self.stop, part[::-1] if j.reverse else part))
            self.reads += 1
        active = False
        for a, b, row in self.queue:
            lo, hi = max(a, y), min(b, last)
            if lo < hi:
                patch = row[:, lo-a:hi-a, x:right]
                out[:, lo-y:hi-y, :right-x] = patch
                if not active:
                    active = bool(patch.any())
        return active


def block_height(volume, job):
    chunks = getattr(volume, "chunks", None)
    return min(int(chunks[1]) if chunks else job.side, job.shape[1])


def quantized(amount, weight, dest):
    # One division. Precomputing a reciprocal can move the last bit across a tie.
    v = np.divide(amount, weight, dtype=np.float32)
    if not np.isfinite(v).all():
        raise FloatingPointError("nonfinite probability")
    np.clip(v, 0, 1, out=v)
    v *= np.float32(255)
    np.rint(v, out=v)
    dest[...] = v


class Band:
    """Pending rows wrap at P. A separate byte plane buffers a 256-row output stripe."""
    def __init__(self, job, sink):
        self.job, self.sink = job, sink
        _, self.h, self.w = job.shape
        self.p = min(self.h, job.side)
        self.z, stop = job.span
        self.length = stop - self.z
        self.front = 0
        self.sums = np.zeros((self.length+2, self.p, self.w), dtype=np.float32)
        self.pending = np.empty((self.length+1, min(SIDE, self.h), self.w), dtype=np.uint8)
        self.writes = 0

    def put(self, y, x, window, flat, deep):
        p = self.job.side
        dy, dx = min(p, self.h-y), min(p, self.w-x)
        cursor = 0
        while cursor < dy:
            start = (y + cursor) % self.p
            n = min(self.p - start, dy - cursor)
            block = self.sums[:, start:start+n, x:x+dx]
            rows = slice(cursor, cursor+n)
            block[0] += window[rows, :dx]
            if flat is not None:
                block[1] += flat[rows, :dx]
                m = self.job.margin
                block[2:] += deep[m:m+self.length, rows, :dx]
            cursor += n

    def finish(self, limit):
        while self.front < limit:
            a, b = self.front % self.p, self.front % SIDE
            count = min(limit-self.front, self.p-a, SIDE-b)
            for left in range(0, self.w, SIDE):
                c = slice(left, left + SIDE)
                v = self.sums[:, a:a+count, c]
                if not (v[0] > 0).all():
                    raise FloatingPointError("missing weight")
                quantized(v[1:], v[0], self.pending[:, b:b+count, c])
                v.fill(0)
            self.front += count
            if b + count == SIDE or self.front == self.h:
                top = self.front - count - b
                slab = self.pending[1:, :b+count]
                if self.job.reverse:
                    slab = slab[::-1]
                for x in range(0, self.w, SIDE):
                    self.sink(self.z, top, x, slab[:, :, x:x+SIDE])
                    self.writes += self.length
                for row in self.pending[0, :b+count]:
                    yield row.copy()


def run_rows(job, volume, window, evaluate, write3, stats=None, *, dense=False):
    """Yield complete 2D rows while handing finalized 3D chunks to a synchronous sink.

    evaluate(active_origins, raw) returns already weighted float32 BYX and BZYX.
    It may not keep references to the input batch buffer. The sink must consume
    each slab before returning. dense=True is an in-RAM control for testing.
    """
    if tuple(volume.shape) != tuple(job.shape) or np.dtype(volume.dtype) != np.uint8:
        raise ValueError("need a matching uint8 ZYX source")
    p = job.side
    if (window.shape != (p,p) or window.dtype != np.float32 or
            not np.isfinite(window).all() or not (window > 0).all()):
        raise ValueError("invalid float32 blend weights")
    reader = Reader(job, volume)
    band = Band(job, write3)
    if dense:
        band.sums = None
        band.p = job.shape[1]
        band.sums = np.zeros((band.length+2, band.p, band.w), dtype=np.float32)
    buf = np.empty((job.batch, job.depth, p, p), dtype=np.uint8)
    groups = active_count = total = 0
    for group in job.groups():
        slots, active = [], []
        for y, x in group:
            raw = buf[len(active)]
            if min(job.shape[1:]) < p:
                raw.fill(0)
            if reader.copy(y, x, raw):
                slots.append(len(active))
                active.append((y,x))
            else:
                slots.append(None)
        if active:
            flat, deep = evaluate(tuple(active), buf[:len(active)])
            if (flat.shape != (len(active),p,p) or deep.shape != (len(active),job.depth,p,p)
                    or flat.dtype != np.float32 or deep.dtype != np.float32):
                raise ValueError("invalid weighted outputs")
            groups += 1
        for (y,x), i in zip(group, slots):
            if not dense and y > band.front:
                yield from band.finish(y)
            if i is None:
                band.put(y,x,window,None,None)
            else:
                band.put(y,x,window,flat[i],deep[i])
        if active:
            del flat, deep
        total += len(group)
        active_count += len(active)
    yield from band.finish(job.shape[1])
    if stats is not None:
        stats.update(total=total, active=active_count, calls=groups, stripes_read=reader.reads,
                     evaluated_chunks=band.writes, accumulator_bytes=band.sums.nbytes,
                     pending_bytes=band.pending.nbytes)
