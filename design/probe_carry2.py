"""Generated CPU allocation probe. Use a fresh CPython 3.12 process with NumPy."""
from pathlib import Path
import argparse
import hashlib
import json
import platform
import statistics
import struct
import sys
import tracemalloc

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import carry2 as c2
import carry

T = 256


def stock(a, r):
    if r:
        a[:, :r] = a[:, T:T+r]


def explicit(a, r):
    if r:
        a[:, :r] = a[:, T:T+r].copy()


def copyto(a, r):
    if r:
        for plane in a:
            np.copyto(plane[:r], plane[T:T+r], casting="no")


def trace(fn, *args):
    if tracemalloc.is_tracing():
        raise RuntimeError("run without another allocation tracer")
    tracemalloc.start(1)
    try:
        before = tracemalloc.get_traced_memory()[0]
        tracemalloc.reset_peak()
        result = fn(*args)
        live, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return result, peak-before, live-before


def summary(values):
    return [min(values), int(statistics.median(values)), max(values)]


def shift(n, r, w):
    # Distinct raw words. Compare the entire buffer, including the unchanged tail.
    words = np.arange(n*(T+r)*w, dtype="u4").reshape(n, T+r, w)
    words += np.uint32(0x3F000000)
    a = np.empty(words.shape, "f4")
    expected = words.copy()
    for plane in expected:
        plane[:r] = plane[T:T+r].copy()
    methods = [stock, c2.move_tail, explicit, copyto]
    peaks = {f.__name__: [] for f in methods}
    retained = []
    for i in range(6):
        j = i % len(methods)
        for f in methods[j:] + methods[:j]:
            a.view("u4")[:] = words
            if i:
                _, peak, live = trace(f, a, r)
                peaks[f.__name__].append(peak)
                retained.append(abs(live))
            else:
                f(a, r)
            if not np.array_equal(a.view("u4"), expected):
                raise AssertionError(f.__name__)
    size = 4*n*r*w
    tol = max(65536, size//50)
    def near(name, target):
        return all(abs(v-target) <= tol for v in peaks[name])
    visible = (near("explicit", size) and near("move_tail", 0)
               and near("copyto", 0) and max(retained) <= tol)
    return dict(planes=n, spill=r, width=w, predicted_B=size, peak_B={k: summary(v) for k,v in peaks.items()},
                max_abs_retained_B=max(retained), controls_ok=visible,
                stock_band="small" if near("stock",0) else "spill" if near("stock",size) else "other")


def consume(fn, job, source, window):
    # Full float32 prediction batches, no model or disk. Each emitted plane is consumed at once.
    digest = hashlib.sha256()
    def evaluate(origins, raw):
        deep = raw.astype("f4")
        deep *= np.float32(1/256)
        deep *= window
        return deep[:, 0].copy(), deep
    def emit(z, y, x, slab):
        digest.update(struct.pack("<3I", z,y,x))
        for plane in slab:
            digest.update(plane.tobytes())
    stats = {}
    for row in fn(job, source, window, evaluate, emit, stats):
        digest.update(row)
    return digest.digest(), stats


def stream(h, w, stride):
    job = carry.Plan((65,h,w), 2.4, stride=stride)
    source = np.broadcast_to(np.arange(1,66,dtype="u1")[:,None,None], job.shape)
    window = np.linspace(.25, 1, 256*256, dtype="f4").reshape(256,256)
    peaks = {"C": [], "C2": []}
    runners = [("C",carry.carry_rows), ("C2",c2.carry_rows)]
    ref = consume(carry.carry_rows,job,source,window)
    if consume(c2.carry_rows,job,source,window) != ref:
        raise AssertionError("warm-up disagreement")
    for i in range(3):
        for name, fn in runners[::(-1 if i%2 else 1)]:
            result, peak, live = trace(consume,fn,job,source,window)
            if result != ref:
                raise AssertionError("output digest or retained array sizes changed")
            peaks[name].append(peak)
    return dict(height=h,width=w,stride=stride,spill=carry.tail(job),
                peak_B={k:summary(v) for k,v in peaks.items()}, digests_equal=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--streams",action="store_true",help="also measure three complete small generated streams")
    args = cli.parse_args()
    tests = [shift(*x) for x in [(64,128,257),(64,128,514),(64,255,269),
                                 (18,32,256),(1,128,257),(64,0,257)]]
    measured = all(t["controls_ok"] and t["stock_band"] ==
                   ("spill" if t["planes"]>1 and t["spill"] else "small") for t in tests)
    report = dict(python=platform.python_version(), numpy=np.__version__, peak_order="min median max",
                  stock_spill_observed=measured, shifts=tests)
    if args.streams and measured:
        report["streams"] = [stream(*x) for x in [(511,769,256),(512,769,256),(512,257,128)]]
    print(json.dumps(report,indent=2))
