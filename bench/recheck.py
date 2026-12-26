"""Independent CPU check of two Hecate exports, in decoded C order.

Usage: python bench/recheck.py REF_FOLDER TEST_FOLDER
Only the two locked jobs are accepted. No input or output files are written.
"""

import hashlib
import json
import os
from pathlib import Path
import sys

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "BLOSC_NTHREADS"):
    os.environ[variable] = "1"

import numpy as np
from PIL import Image


# Shape ZYX -> (reported spacing, reverse, central depth, evaluated Z in input order).
JOBS = {
    (109, 4096, 4096): (2.399, False, 64, (23, 85)),
    (21, 3072, 3072): (9.596, True, 16, (3, 19)),
}


def check(condition):
    if not condition:
        raise ValueError("unsupported or inconsistent export")


def encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"))


def metadata(path):
    def distinct(fields):
        data = dict(fields)
        check(len(data) == len(fields))
        return data

    result = json.loads(path.read_bytes(), object_pairs_hook=distinct)
    check(isinstance(result, dict))
    encode(result)
    return result


def describe(root):
    png = metadata(root / "image.json")
    spec = metadata(root / "volume.zarr" / ".zarray")
    attrs = metadata(root / "volume.zarr" / ".zattrs")
    shape = tuple(spec["shape"])
    check(all(type(v) is int for v in shape) and shape in JOBS)
    spacing, reverse, depth, interval = JOBS[shape]
    check(spec["zarr_format"] == 2 and spec["chunks"] == [1, 256, 256])
    check(spec["dtype"] == "|u1" and spec["order"] == "C" and spec["fill_value"] == 0)
    check(spec.get("dimension_separator", ".") == "." and spec.get("filters") is None)
    codec = spec["compressor"]
    check((codec["id"], codec["cname"], codec["clevel"], codec["shuffle"]) == ("blosc", "zstd", 3, 2))
    check(png["sampling_um"] == spacing and png["reverse_z"] is reverse)
    check(png["shape_yx"] == list(shape[1:]) and png["central_depth"] == depth)
    for key in ("checkpoint", "sampling_um", "shape_yx", "reverse_z", "central_depth",
                "precision", "stride", "probabilities"):
        check(encode(attrs[key]) == encode(png[key]))
    check(attrs["axes"] == ["z", "y", "x"] and attrs["z_order"] == "same as input")
    check(attrs["spacing_um"] == [spacing] * 3)
    check(encode(attrs["evaluated_z_interval"]) == encode(interval))
    return shape, {"image_json": png, "zarray": spec, "zattrs": attrs}


class Counts:
    def __init__(self):
        self.streams = (hashlib.sha256(), hashlib.sha256())
        self.hist = np.zeros((2, 256), dtype=np.int64)
        self.changed = 0
        self.outside = [0, 0]

    def add(self, a, b, outside=False):
        check(a.shape == b.shape and a.dtype == b.dtype == np.uint8)
        self.changed += int(np.count_nonzero(a != b))
        for i, slab in enumerate((a, b)):
            flat = np.ascontiguousarray(slab).reshape(-1)
            self.streams[i].update(memoryview(flat))
            self.hist[i] += np.bincount(flat, minlength=256)
            if outside:
                self.outside[i] += int(np.count_nonzero(flat))

    def result(self, sites, order):
        check(np.all(self.hist.sum(axis=1) == sites))
        hashes = [h.hexdigest() for h in self.streams]
        ok = self.changed == 0 and hashes[0] == hashes[1] and not any(self.outside)
        return {
            "ok": ok,
            "order": order,
            "sites": sites,
            "changed": self.changed,
            "nonzero": (sites - self.hist[:, 0]).tolist(),
            "outside_interval_nonzero": self.outside,
            "sha256": hashes,
            "uint8_histograms": self.hist.tolist(),
        }


def compare_png(roots, shape):
    _, h, w = shape
    counts = Counts()
    with (
        Image.open(roots[0] / "image.png", formats=["PNG"]) as a,
        Image.open(roots[1] / "image.png", formats=["PNG"]) as b,
    ):
        for im in (a, b):
            check(im.mode == "L" and im.n_frames == 1 and im.size == (w, h))
        for y in range(0, h, 256):
            bounds = (0, y, w, min(h, y + 256))
            counts.add(np.asarray(a.crop(bounds)), np.asarray(b.crop(bounds)))
    return counts.result(h * w, "YX")


def compare_volume(roots, shape, descriptions):
    # Import only after closing both decoded PNGs. Each slab is at most 1 MiB.
    import zarr
    from numcodecs import blosc

    check(zarr.__version__.split(".")[0] == "3")
    blosc.set_nthreads(1)
    d, h, w = shape
    lo, hi = JOBS[shape][3]
    counts = Counts()
    with zarr.config.set({"async.concurrency": 1, "threading.max_workers": 1}):
        arrays = [zarr.open_array(str(p / "volume.zarr"), mode="r", zarr_format=2) for p in roots]
        for arr, info in zip(arrays, descriptions, strict=True):
            check(arr.shape == shape and arr.chunks == (1, 256, 256))
            check(arr.dtype == np.dtype("uint8") and arr.fill_value == 0)
            check(encode(arr.attrs.asdict()) == encode(info["zattrs"]))
        a, b = arrays
        for z in range(d):
            for y in range(0, h, 256):
                counts.add(a[z, y:y+256, :], b[z, y:y+256, :], not lo <= z < hi)
    result = counts.result(d * h * w, "ZYX")
    result["evaluated_z_interval"] = [lo, hi]
    result["outside_interval_sites"] = (d - hi + lo) * h * w
    return result


def run(roots):
    (shape, left), (other, right) = map(describe, roots)
    check(shape == other)
    same = {k: encode(left[k]) == encode(right[k]) for k in left}
    png = compare_png(roots, shape)
    volume = compare_volume(roots, shape, (left, right))
    return {"ok": all(same.values()) and png["ok"] and volume["ok"],
            "pair_order": ["reference", "test"], "shape_zyx": shape,
            "metadata_equal": same, "png": png, "volume": volume}


if __name__ == "__main__":
    try:
        check(len(sys.argv) == 3)
        report = run(tuple(map(Path, sys.argv[1:])))
    except Exception as exc:  # noqa: BLE001 - never print paths or file contents.
        print(encode({"ok": False, "error": type(exc).__name__}))
        sys.exit(2)
    print(encode(report))
    sys.exit(0 if report["ok"] else 1)
