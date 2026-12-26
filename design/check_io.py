"""Synthetic read-once / write-once replay against an independent dense sum.

Run with python -B design/check_io.py. NumPy only. No files are opened as data.
"""
import sys
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np


def ensure(condition, message):
    if not condition:
        raise AssertionError(message)


def chunk_keys(a, b, chunks):
    return product(*(range(start // n, (end-1)//n + 1)
                     for start, end, n in zip(a, b, chunks, strict=True)))


class Source:
    """Count logical chunk intersections at the array interface, before caching."""
    def __init__(self, body, chunks):
        self.shape = body.shape
        self.dtype = body.dtype
        self.chunks = chunks
        self._body = body
        self.reads = Counter()

    def __getitem__(self, box):
        ensure(len(box) == 3 and all(isinstance(s, slice) for s in box), "3D slice expected")
        lo, hi, step = zip(*(s.indices(length) for s,length in zip(box,self.shape)))
        ensure(step == (1, 1, 1) and all(b>a for a,b in zip(lo,hi)), "Invalid read")
        self.reads.update(chunk_keys(lo, hi, self.chunks))
        return self._body[box].copy()


class Sink:
    def __init__(self, shape, low, high):
        self.volume = np.zeros(shape, dtype=np.uint8)
        self.low = low
        self.high = high
        self.writes = Counter()

    def write(self, z, y, x, values):
        _, h, w = self.volume.shape
        ensure(z == self.low and 0 <= x < w and 0 <= y < h and not (y % 256 or x % 256),
               "Unaligned write or incorrect z offset")
        shape = (self.high-z, min(256,h-y), min(256,w-x))
        ensure(values.dtype == np.uint8 and values.shape == shape,
               f"Output chunk size {values.shape} vs {shape}")
        self.writes.update((k, y//256, x//256) for k in range(z,self.high))
        self.volume[z:self.high,y:y+256,x:x+256] = values


def weighted(origins, raw, window):
    """Asymmetric depth/position signal with global column support."""
    b,d,p,q = raw.shape
    ensure(p == q and p == window.shape[0] and raw.dtype == np.uint8, "Padded shape")
    ensure(isinstance(origins,tuple) and len(origins) == b, "Origin batch")
    ensure(raw.any(axis=(1,2,3)).all(), "Unexpected blank in the active batch")
    support = raw.any(axis=1)
    planes = raw.astype(np.float32)
    planes *= np.float32(1/512)
    planes += np.linspace(.015,.223,d,dtype=np.float32)[None,:,None,None]
    bias = np.array([(3*y+7*x) % 43 for y,x in origins], np.float32) / np.float32(211)
    planes += bias[:,None,None,None]
    surface = (planes[:,0]*np.float32(.7) + planes[:,-1]*np.float32(.3))
    surface *= support
    planes *= support[:,None]
    return surface * window, planes * window


def dense(source, depth, yx, stride, batch, reverse, margin, window):
    z,h,w = source.shape
    p = yx
    oriented = np.flip(source,0) if reverse else source
    center = z//2-depth//2
    slab = oriented[center:center+depth]
    start = z-center-depth if reverse else center
    def axis(n):
        stop = max(0, n-p)
        return sorted(set(range(0, stop+1, stride)) | {stop})

    order = list(product(axis(h), axis(w)))
    sums = np.zeros((depth+1,h,w), np.float32)
    weights = np.zeros((h,w), np.float32)
    batches = []
    for first in range(0,len(order),batch):
        active = []
        for y,x in order[first:first+batch]:
            view = slab[:, y:y+p, x:x+p]
            _,ny,nx = view.shape
            weights[y:y+p,x:x+p] += window[:ny,:nx]
            if not view.any():
                continue
            active.append((y,x))
            padded = np.zeros((1,depth,p,p), np.uint8)
            padded[0,:,:ny,:nx] = view
            patch,planes = weighted(((y,x),),padded,window)
            sums[0,y:y+p,x:x+p] += patch[0,:ny,:nx]
            sums[1:,y:y+p,x:x+p] += planes[0,:,:ny,:nx]
        if active:
            batches.append(tuple(active))
    ensure(weights.min() > 0, "Hole in dense coverage")
    sums /= weights
    np.clip(sums,0,1,out=sums)
    sums *= np.float32(255)
    np.rint(sums, out=sums)
    rounded = sums.astype(np.uint8)
    out = np.zeros_like(source)
    cells = rounded[1+margin:1+depth-margin]
    out[start+margin:start+depth-margin] = cells[::-1] if reverse else cells
    return rounded[0],out,start,batches


def check(run_rows, Plan, spacing, h, w, chunks, stride, batch, reverse, extra, pattern):
    d,p,m = (64,256,1) if spacing == 2.4 else (16,64,0)
    data = np.random.default_rng(8021).integers(0,256,(d+extra,h,w),dtype=np.uint8)
    if pattern == "blank":
        data.fill(0)
    elif pattern == "hole":
        data[:,:p,:p] = 0
    elif pattern == "edges":
        data.fill(0)
        data[0] = 95
        data[-1] = 127
    data[:,:,3::17] = 0
    data.flags.writeable = False
    axis = np.linspace(.03, .999, p, dtype=np.float32)
    window = axis[:,None] * axis[None,::-1]
    np.maximum(window, np.float32(.001), out=window)
    expected, volume, start, batches = dense(data,d,p,stride,batch,reverse,m,window)
    source = Source(data,chunks)
    target = Sink(data.shape, start+m, start+d-m)
    seen = []
    def evaluate(origins, raw):
        seen.append(tuple(origins))
        for (y,x),tile in zip(origins,raw,strict=True):
            crop = data[start:start+d,y:y+p,x:x+p]
            _,ny,nx = crop.shape
            np.testing.assert_array_equal(tile[:,:ny,:nx],crop[::-1] if reverse else crop)
            ensure(not tile[:,ny:].any() and not tile[:,:,nx:].any(), "Nonzero padding")
        return weighted(origins,raw,window)
    job = Plan(shape=data.shape, spacing=spacing, reverse=reverse, stride=stride, batch=batch)
    rows = [r.copy() for r in run_rows(job,source,window,evaluate,target.write)]
    ensure(len(rows)==h and all(row.shape==(w,) and row.dtype==np.uint8 for row in rows),
           "Wrong PNG row stream")
    ensure(seen == batches, "Active order or batch membership differs")
    np.testing.assert_array_equal(np.stack(rows),expected)
    np.testing.assert_array_equal(target.volume,volume)
    for name, actual, desired in (
        ("input",source.reads,chunk_keys((start,0,0),(start+d,h,w),chunks)),
        ("output",target.writes,chunk_keys((start+m,0,0),(start+d-m,h,w),(1,256,256)))):
        expected_keys = Counter(desired)
        ensure(actual == expected_keys, f"{name}: missing={len(expected_keys-actual)}, "
               f"extra/repeated={len(actual-expected_keys)}, max={max(actual.values(), default=0)}")
    return len(source.reads),len(target.writes),len(batches)


CASES = [
    (9.6, 257, 513, (5,77,113), 32, 4, True, 7, "hole"),
    (9.6, 513, 257, (33,128,128), 64, 3, False, 8, "random"),
    (2.4, 257, 513, (11,128,128), 128, 2, True, 5, "hole"),
    (2.4, 513, 257, (31,103,88), 256, 1, False, 3, "random"),
    (2.4, 31, 14, (128,32,256), 128, 2, True, 0, "edges"),
    (9.6, 1, 9, (1,1,3), 1, 1, True, 1, "blank"),
    (9.6, 68, 71, (4,64,64), 1, 3, False, 29, "random"),
    (9.6, 256, 256, (16,256,256), 32, 8, True, 0, "random"),
]


if __name__ == "__main__":
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from stream_core import Plan, run_rows
    for case in CASES:
        print("PASS",case,"read, write, batches",check(run_rows,Plan,*case),flush=True)
