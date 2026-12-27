# SPDX-License-Identifier: MIT
"""Generated CPU stream parity. Fixed small case only. No timing or memory benchmark."""
import io
import math
import sys
from hashlib import sha256
from itertools import batched, product
from pathlib import Path
from types import CodeType, ModuleType

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
PINS = {
    "S": "dc5fb41f4b83d4b801dd6c3d476c16ca60542b8fd050df6b175502452ad04228",
    "C": "7ca24696548ce83485da9bf212f12f4fdd917e44c1e16383e6b524ebac5cbf58",
    "C2": "9b95db8f851eacc8b82ded1799d690f36b616b2c06ee5133140dc57e1ca501f8",
}
H, W = 858, 751
ORIGINS = tuple(product((0, 128, 256, 384, 512, 602), (0, 128, 256, 384, 495)))
PAIRS = tuple(batched(ORIGINS, 2))
BLANK = {(0, 0), (0, 128), (128, 0), (384, 128)}
CALLS = tuple(active for pair in PAIRS if (active := tuple(o for o in pair if o not in BLANK)))
PROBES = ((0,0), (0,750), (127,177), (128,128), (191,191), (200,380), (255,414), (256,414),
          (270,128), (383,500), (384,500), (511,512), (512,512), (601,512), (602,512),
          (603,511), (603,512), (639,130), (640,130), (767,551), (768,551), (800,0), (857,750))
DEPTHS = (23, 24, 43, 54, 72, 83, 84)
SAMPLES = ((0,0,0), (1,17,127), (31,128,128), (62,192,31), (63,255,255))


def check(ok, label):
    if not ok:
        raise ValueError(label)


def load(name, arm, path, body):
    check(sha256(body).hexdigest() == PINS[arm], f"Check {arm} revision and LF endings")
    module = ModuleType(name)
    module.__file__ = str(path)
    if arm == "S":
        check(name not in sys.modules, "Run in a fresh interpreter")
        sys.modules[name] = module
    saved = sys.path[:]
    try:
        exec(compile(body, str(path), "exec"), vars(module))
    finally:
        sys.path[:] = saved
    return module


def programs():
    path = HERE.parent / "stream_core.py"
    core = load("stream_core", "S", path, path.read_bytes())
    path = HERE / "carry.py"
    raw = path.read_bytes()
    carry = load("carry_original", "C", path, raw)
    old = b"sums[:,:extra] = sums[:,T:T+extra]"
    new = b"for plane in sums: plane[:extra] = plane[T:T+extra]"
    check(raw.count(old) == 1 and new not in raw, "Unexpected carry source")
    plane = load("carry_direct", "C2", path, raw.replace(old, new))
    codes = []
    for mod in (carry, plane):
        check(mod.carry_rows.__globals__ is vars(mod) and mod.Plan is core.Plan
              and mod.Reader is core.Reader and mod.quantized is core.quantized, "Wrong binding")
        nested, = (c for c in mod.carry_rows.__code__.co_consts
                   if isinstance(c, CodeType) and c.co_name == "retire")
        codes.append(nested.co_code)
    check(codes[0] != codes[1], "Expected two different carry operations")
    return core.Plan, (core.run_rows, carry.carry_rows, plane.carry_rows)


class Stripes:
    shape, chunks, dtype = (109, H, W), (109, 128, 128), np.dtype("u1")

    def __init__(self):
        self.top = 0
        self.digest = sha256()

    def __getitem__(self, key):
        y0, y1 = self.top, min(self.top + 128, H)
        check(y0 < H and key == (slice(22,86), slice(y0,y1), slice(None)), "Source request")
        y = np.arange(y0, y1, dtype="i4")[:, None]
        x = np.arange(W, dtype="i4")[None, :]
        xy = ((5*y + 37*(y//31) + 13*x + 17*(x//109) + 3*(x//19)) % 128 + 1).astype("u1")
        dz = ((19*np.arange(22,86) + 17) % 128).astype("u1")
        stripe = dz[:, None, None] + xy
        if y0 < 256:
            stripe[:, :, :384] = 0
        elif y0 < 384:
            stripe[:, :, :256] = 0
        elif y0 < 640:
            stripe[:, :, 128:384] = 0
        self.digest.update(stripe)
        self.top = y1
        return stripe


def pixel(z, y, x):
    if (y < 256 and x < 384) or (256 <= y < 384 and x < 256) or (384 <= y < 640 and 128 <= x < 384):
        return 0
    return 1 + (13*x + 17*(x//109) + 3*(x//19) + 5*y + 37*(y//31)) % 128 + (19*z+17) % 128


def expected(y, x):
    # Independent point calculation. Even a skipped patch contributes weight.
    f = np.float32
    total = f(0)
    sums = np.zeros(1 + len(DEPTHS), dtype="f4")
    count = 0
    for pair in PAIRS:
        live = [p for p in pair if p not in BLANK]
        for a, b in pair:
            if a <= y < a+256 and b <= x < b+256:
                count += 1
                wy = f(math.sin(math.pi*(y-a+1)/257)**2)
                wx = f(math.sin(math.pi*(x-b+1)/257)**2)
                weight = f(wy*wx)
                total += weight
                if (a,b) in live:
                    k = (a//17 + 3*(b//5) + 5*live.index((a,b)) + 11*len(live)) % 64
                    m = 73 + 3*k % 37 + sum(pixel(z,y,x) for z in (22,53,85))
                    sums[0] += f(m*float(weight)/1024)
                    for j,z in enumerate(DEPTHS, 1):
                        v = pixel(z,y,x) + 16 + k + 7*(z-22) % 29
                        sums[j] += f(v*float(weight)/512)
    if (y,x) in ((603,511), (603,512)):
        check(count == (9 if x == 511 else 6), "Shifted origin")
    return [round(float(f(f(v/total)*f(255)))) for v in sums]


def run(Plan, runner, arm):
    nominal = []
    class Logged(Plan):
        def groups(self):
            for pair in super().groups():
                nominal.append(pair)
                yield pair

    source = Stripes()
    plan = Logged(source.shape, 2.401, reverse=False, stride=128, batch=2)
    check((plan.begin, plan.span, plan.side) == (22, (23,85), 256), "Geometry")
    tap = np.hanning(258)[1:-1].astype("f4")
    window = np.outer(tap, tap)
    w2, w3 = window*np.float32(1/1024), window*np.float32(1/512)
    bias = (7*np.arange(64) % 29).astype("f4")[:, None, None]
    flat = np.empty((2,256,256), dtype="f4")
    deep = np.empty((2,64,256,256), dtype="f4")
    calls = []

    def evaluate(origins, raw):
        n = len(origins)
        check(len(calls) < len(CALLS) and origins == CALLS[len(calls)]
              and raw.shape == (n,64,256,256) and raw.dtype == np.uint8, "Active batch")
        calls.append(origins)
        for i,(y,x) in enumerate(origins):
            for z,v,u in SAMPLES:
                check(raw[i,z,v,u] == pixel(z+22,y+v,x+u), "Input sentinel")
            k = (y//17 + 3*(x//5) + 5*i + 11*n) % 64
            np.add(raw[i,0], raw[i,31], out=flat[i], dtype="f4")
            flat[i] += raw[i,63]
            flat[i] += 73 + 3*k % 37
            flat[i] *= w2
            np.add(raw[i], bias + (16+k), out=deep[i], dtype="f4")
            deep[i] *= w3
        return flat[:n], deep[:n]

    stage = np.empty(62*256*256, dtype="u1")
    image = np.empty((H,W), dtype="u1")
    volume = sha256()
    points = {}
    tiles = 0
    rows = 0

    def emit(z, y, x, block):
        nonlocal tiles
        ny, nx = min(256,H-y), min(256,W-x)
        check(tiles < 12 and (z,y,x) == (23,256*(tiles//3),256*(tiles%3)) and rows == y
              and block.shape == (62,ny,nx) and block.dtype == np.uint8, "Slab order or clipping")
        buf = stage[:block.size].reshape(block.shape)
        np.copyto(buf, block, casting="no")
        volume.update(buf)
        for r,c in PROBES:
            if y <= r < y+ny and x <= c < x+nx:
                points[r,c] = [int(buf[k-23,r-y,c-x]) for k in DEPTHS]
        tiles += 1

    stats = {}
    for line in runner(plan, source, window, evaluate, emit, stats):
        check(rows < H and tiles == 3*(1+rows//256) and line.shape == (W,)
              and line.dtype == np.uint8, "Row order or clipping")
        image[rows] = line
        rows += 1
    check(tuple(nominal) == PAIRS and tuple(calls) == CALLS
          and source.top == rows == H and tiles == 12, "Incomplete work")
    counts = (dict(total=30, active=26, calls=14, stripes_read=7, evaluated_chunks=744,
                   accumulator_bytes=4*64*256*W, pending_bytes=63*256*W)
              if arm == "S" else dict(floats=4*64*384*W, png=256*W, tile=62*256*256))
    check(stats == counts, "Runner counters")
    for r,c in PROBES:
        check([int(image[r,c]), *points[r,c]] == expected(r,c), "Scalar check")
    with io.BytesIO() as wire:
        Image.fromarray(image).save(wire, format="PNG", compress_level=0)
        png = sha256(wire.getvalue()).digest()
        wire.seek(0)
        with Image.open(wire, formats=["PNG"]) as result:
            check(result.mode == "L" and result.size == (W,H)
                  and np.array_equal(np.asarray(result),image), "PNG readback")
    return source.digest.digest(), sha256(image).digest(), volume.digest(), png


def main():
    check(len(sys.argv) == 1, "Fixed 751-column exercise. No arguments accepted.")
    Plan, runners = programs()
    results = [run(Plan, fn, label) for fn,label in zip(runners, ("S","C","C2"), strict=True)]
    check(results[0] == results[1] == results[2], "Stream digests differ")
    print("PASS  Generated CPU streams agree: S, C and direct-loop C2.")
    print("7 reads, 15 pairs, 26 active patches, 14 calls, 12 slabs, 23 checked points.")
    print("644358 map bytes, 39950196 depth bytes. No memory or timing measurement.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        raise SystemExit(f"Check stopped. {exc}") from None
