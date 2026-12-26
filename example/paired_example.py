"""Exercise Hecate Rows with invented signals. Requires CPython 3.12 and no model."""
import argparse
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from numcodecs import Blosc, blosc
from PIL import Image
import zarr


def fixture(path):
    """A disc, a 3 by 5 corner beyond both chunk edges, and one single-depth dot."""
    z, y, x = np.ogrid[:67, :259, :261]
    region = ((y - 93)**2 + (x - 63)**2 < 47**2) | ((y >= 256) & (x >= 256))
    pixels = (((13*z + 3*y + 5*x) % 121 + 1) * region).astype("u1")
    pixels[32, 180, 204] = 93
    pixels[0, 1, 2] = pixels[-1, 1, 2] = 99  # Outside every crop.
    src = zarr.open_array(str(path), mode="w-", zarr_format=2,
                          shape=pixels.shape, chunks=(17, 73, 109), dtype="u1")
    src[:] = pixels
    return pixels, zarr.open_array(str(path), mode="r")


def stream(job, source, folder, attrs):
    from stream_core import run_rows
    from hecate_rows import Sink

    y, x = np.ogrid[:job.side, :job.side]
    window = ((2*y + x) % 7 + 1).astype("f4") / np.float32(8)
    level = np.arange(job.depth, dtype="f4")[None, :, None, None]

    def evaluate(origins, raw):
        # Active (y, x) origins only. The borrowed uint8 batch is already in model Z order.
        valid = raw.any(axis=1)
        flat = (255 - raw[:, 0].astype("f4")) * valid
        deep = (raw.astype("f4") + level) * valid[:, None]
        # Return weighted float32 BYX and BZYX, including BOTH fine margin planes.
        return flat / np.float32(255) * window, deep / np.float32(255) * window

    sink = Sink(folder / "volume.zarr", job, attrs)
    stats = {}
    rows = run_rows(job, source, window, evaluate, sink.put, stats)
    # Exhaust the iterator. This also finishes the last Zarr writes and populates stats.
    image = np.stack(list(rows))  # Pillow holds this tiny 2D image in memory.
    Image.fromarray(image).save(folder / "image.png")
    return dict(stats, stored_chunks=sink.n, encoded_bytes=sink.size)


def expected(pixels, depth, trim, reverse, folder, attrs):
    # No grid, patch evaluator, Plan indexing, blending, or candidate chunk writer.
    # Each overlapping prediction is the same integer / 255 before weighting.
    center = (len(pixels) - depth) // 2
    indices = np.arange(center, center + depth)
    if reverse:
        indices = len(pixels) - 1 - indices
    valid = pixels[indices].any(axis=0)
    flat = np.where(valid, 255 - pixels[indices[0]], 0).astype("u1")
    full = np.zeros_like(pixels)
    for k in range(trim, depth - trim):
        z = indices[k]
        full[z] = np.where(valid, pixels[z] + k, 0)
    # Every retained plane contains a nonzero pixel at the bottom right.
    np.testing.assert_array_equal(np.flatnonzero(full[:, -1, -1]),
                                  np.arange(*attrs["evaluated_z_interval"]))
    Image.fromarray(flat).save(folder / "image.png")
    array = zarr.open_array(str(folder / "volume.zarr"), mode="w-", zarr_format=2,
                            shape=full.shape, chunks=(1, 256, 256), dtype="u1", fill_value=0,
                            compressor=Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE))
    array.attrs.update(attrs)
    array[:] = full
    return flat, full


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rows_dir", type=Path, help="directory containing stream_core.py")
    parser.add_argument("new_output", type=Path, help="unused directory with an existing parent")
    args = parser.parse_args()
    sys.path.insert(0, str(args.rows_dir.resolve(strict=True)))
    from stream_core import Plan
    from hecate_rows import describe

    blosc.set_nthreads(1)
    zarr.config.set({"async.concurrency": 1, "threading.max_workers": 1})
    args.new_output.mkdir()
    pixels, source = fixture(args.new_output / "invented.zarr")
    info = SimpleNamespace(checkpoint=Path("synthetic-no-checkpoint"), precision="fp32")
    results = {}
    for scale, pitch, depth, trim in [("coarse", 9.6, 16, 0), ("fine", 2.4, 64, 1)]:
        for reverse in (False, True):
            name = scale + ("-reverse" if reverse else "-forward")
            root = args.new_output / name
            job = Plan(source.shape, pitch, reverse=reverse, batch=3)
            sidecar, attrs = describe(job, info)
            for folder in (root / "rows", root / "expected"):
                folder.mkdir(parents=True)
                (folder / "image.json").write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf8")
            stats = stream(job, source, root / "rows", attrs)
            flat, full = expected(pixels, depth, trim, reverse, root / "expected", attrs)
            with Image.open(root / "rows/image.png") as image:
                np.testing.assert_array_equal(np.asarray(image), flat, strict=True)
            disk = zarr.open_array(str(root / "rows/volume.zarr"), mode="r")
            np.testing.assert_array_equal(disk[:], full, strict=True)
            results[name] = dict(stats, interval=attrs["evaluated_z_interval"],
                                 png_nonzero=int(np.count_nonzero(flat)),
                                 volume_nonzero=int(np.count_nonzero(full)))
            print("PASS", name, results[name])
    (args.new_output / "verified.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
