# SPDX-License-Identifier: MIT
"""Check the paired collector offline with Python 3.12+ and NumPy.

From a trusted checkout run python -I -B sdkrows/check_offline.py.
The generated evaluator checks array handling only. It does not test
model predictions, the Ink SDK, file publication or performance.
"""
from hashlib import sha256
from importlib.machinery import PathFinder
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

CORE = "dc5fb41f4b83d4b801dd6c3d476c16ca60542b8fd050df6b175502452ad04228"


def check(ok, message):
    if not ok:
        raise AssertionError(message)


def local_collector():
    root = Path(__file__).resolve().parents[1]
    check(sys.flags.isolated and sys.dont_write_bytecode, "run with -I -B")
    files = {"stream_core": root / "stream_core.py",
             "sdkrows": root / "sdkrows/__init__.py",
             "sdkrows.compute": root / "sdkrows/compute.py"}
    for name, source in files.items():
        search = source.parent if "." in name else root
        spec = PathFinder.find_spec(name, [str(search)])
        check(source.is_file() and source.resolve() == source and spec and spec.origin
              and Path(spec.origin) == source, "missing local " + name)
        if name in sys.modules:
            check(Path(sys.modules[name].__file__).resolve() == source, "unexpected " + name)
    check(sha256(files["stream_core"].read_bytes()).hexdigest() == CORE,
          "expected stream_core.py from Hecate Rows 8eb3e85")
    sys.path.insert(0, str(root))
    try:
        import stream_core
        from sdkrows import compute
    finally:
        sys.path.pop(0)
    for name, source in files.items():
        check(Path(sys.modules[name].__file__).resolve() == source, "unexpected source for " + name)
    return compute


def exercise(compute, fine, reverse, blank=False):
    # Odd spare depth makes the two central selections differ by one.
    if fine:
        shape, pitch, depth, side, batch = (67, 3, 5), 2.4, 64, 256, 1
        total, strips, tiles = 1, 1, 1
        lo, hi = (3, 65) if reverse else (2, 64)
        groups = [((0, 0),)]
        points = [(5, 0, 0, 11), (8, 2, 4, 37)]
    else:
        # Eight starts per axis. Only the first two and last windows are active.
        shape, pitch, depth, side, batch = (19, 257, 259), 9.6, 16, 64, 2
        total, strips, tiles = 64, 5, 4
        lo, hi = (2, 18) if reverse else (1, 17)
        groups = [((0, 0), (0, 32)), ((193, 195),)]
        points = [(5, 0, 0, 11), (6, 0, 32, 31), (7, 0, 33, 41), (8, 256, 258, 53)]
    if blank:
        groups, points = [], []

    source = np.zeros(shape, dtype=np.uint8)
    source[0, 1, 1] = 201  # outside both selections, never activates a window
    for z, y, x, value in points:
        source[z, y, x] = value
    source.flags.writeable = False
    geometry = SimpleNamespace(sampling_um=pitch, patch_size=(depth, side, side),
                               margin=int(fine), xy_stride=4 if fine else 1,
                               divisor=200.0 if fine else 255.0)
    job = compute._plan(source, (pitch,) * 3, geometry, reverse, None, batch)
    check(job.span == (lo, hi), "selected depth interval")

    window = np.ones((side, side), np.float32)
    window[:, 32] = 3
    levels = np.arange(1, depth + 1, dtype=np.float32) / np.float32(128)
    calls = []

    def evaluate(origins, raw):
        calls.append(origins)
        check(calls == groups[:len(calls)], "active windows or batch order")
        check(raw.shape == (len(origins), depth, side, side) and raw.dtype == np.uint8,
              "input batch layout")
        flat = raw.any(axis=1) * window
        deep = flat[:, None] * levels[None, :, None, None]
        for i, (y0, x0) in enumerate(origins):
            count = 0
            for z, y, x, value in points:
                if 0 <= y - y0 < side and 0 <= x - x0 < side:
                    k = depth + 1 - z if reverse else z - 1
                    check(raw[i, k, y - y0, x - x0] == value, "patch placement")
                    count += 1
            check(np.count_nonzero(raw[i]) == count, "nonzero padding or stray voxel")
            flat[i] *= 0.25 if x0 == 0 else 0.75
        return flat, deep

    image, volume, stats = compute._collect(job, source, window, evaluate)
    check(calls == groups, "incomplete calls")
    # Overlap at x=32 has weights 3 and 1. At x=33 both weights are 1.
    # For depth scores, round(255*k/128) equals 2*k for k in 1..63.
    expected = np.zeros(shape[1:], np.uint8)
    native = np.zeros(shape, np.uint8)
    for _, y, x, _ in points:
        expected[y, x] = 64 if fine else {0: 64, 32: 96, 33: 128, 258: 191}[x]
        for z in range(lo, hi):
            native[z, y, x] = 2 * (depth + 2 - z if reverse else z)
    for label, got, want in (("map", image, expected), ("volume", volume, native)):
        check(got.dtype == np.uint8 and np.array_equal(got, want), label + " bytes")
    active = sum(map(len, groups))
    counters = dict(total=total, tile_count=total, active=active, calls=len(groups),
                    blank_tiles_skipped=total-active, stripes_read=strips, stride=side//2,
                    evaluated_chunks=tiles*(hi-lo), evaluated_z_interval=[lo, hi],
                    reverse=reverse)
    for key, value in counters.items():
        check(stats[key] == value, "counter " + key)


# Keep the metadata check tied to the same trusted checkout as the collector.
def local_metadata():
    root = Path(__file__).resolve().parents[1]
    pins = {
        "hecate_rows.py": "b56c664b24b613bb0a9010aecd8be390ce586f68d3f9048b285d8b0d37867b41",
        "sdkrows/__init__.py": "3457fae3cd68b4c98ee917d9bbca848e49a9ca7356c68fe27c82cc2d71756363",
        "sdkrows/compute.py": "d7621025bd4589f0e34d01012d1ae696eb023f737ced746a94aabfdc7469a693",
        "sdkrows/product.py": "5940b9f9b9f3ba2b0493e8b7634e98bb67c613cab7500f513a5e09f30f88de0c",
    }
    for name, pin in pins.items():
        path = root / name
        check(path.resolve(strict=True) == path and sha256(path.read_bytes()).hexdigest() == pin,
              "unexpected source for " + name)
    collector = local_collector()
    files = {"hecate_rows": root / "hecate_rows.py",
             "sdkrows.product": root / "sdkrows/product.py"}
    for name, source in files.items():
        spec = PathFinder.find_spec(name, [str(source.parent)])
        check(spec and spec.origin and Path(spec.origin) == source, "missing local " + name)
        if name in sys.modules:
            check(Path(sys.modules[name].__file__).resolve() == source, "unexpected " + name)
    sys.path.insert(0, str(root))
    try:
        import hecate_rows
        from sdkrows import product
    finally:
        sys.path.pop(0)
    for name, source in files.items():
        check(Path(sys.modules[name].__file__).resolve() == source, "unexpected source for " + name)
    return collector, hecate_rows, product


def metadata(rows, product, nominal, reverse, pitch):
    shape = (67, 3, 5) if nominal == 2.4 else (19, 257, 259)
    interval = {(2.4, False): [2, 64], (2.4, True): [3, 65],
                (9.6, False): [1, 17], (9.6, True): [2, 18]}[nominal, reverse]
    # The synthetic name exists only in memory. No file is opened.
    tag = Path("example") / "synthetic-marker.mock"
    args = SimpleNamespace(checkpoint=tag, precision="fp32")
    job = rows.Plan(shape, pitch, reverse)
    _, reference = rows.describe(job, args)
    check(reference["checkpoint"] == tag.name and reference["spacing_um"] == [pitch]*3,
          "unexpected Rows descriptor")
    attrs = product.volume_metadata(shape, pitch, reverse, None, tag, args.precision)
    text = {"z_order", "outside_evaluated_z", "probabilities", "background"}
    check(type(attrs) is dict and set(attrs) == text | {"axes", "spacing_um", "evaluated_z_interval"},
          "unexpected volume keys")
    check(tag.name not in repr(attrs), "checkpoint name in volume metadata")
    for key in text:
        check(type(attrs[key]) is str and attrs[key] and attrs[key] == reference[key],
              "descriptor mismatch for " + key)
    for key, expected, kind in (("axes", ["z", "y", "x"], str),
                                ("spacing_um", [nominal]*3, float),
                                ("evaluated_z_interval", interval, int)):
        value = attrs[key]
        check(type(value) is list and value == expected and all(type(v) is kind for v in value),
              "unexpected " + key)


def main():
    collector, rows, product = local_metadata()
    done = []
    for fine in (False, True):
        for reverse in (False, True):
            exercise(collector, fine, reverse)
            done.append(("collector", 2.4 if fine else 9.6, reverse, False))
    exercise(collector, False, True, blank=True)
    done.append(("collector", 9.6, True, True))
    for nominal, offset in ((2.4, 2.43), (9.6, 9.48)):
        for reverse in (False, True):
            for pitch in (nominal, offset):
                metadata(rows, product, nominal, reverse, pitch)
                done.append(("metadata", nominal, reverse, pitch))
    return tuple(done)


if __name__ == "__main__":
    passed = main()
    print("PASS 5 generated paired collector checks and 8 metadata checks")
