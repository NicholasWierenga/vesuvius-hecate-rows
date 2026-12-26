"""Exact, read-only comparison of two local paired Hecate exports."""

import argparse
import json
import math
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
from numcodecs import Blosc, blosc
from PIL import Image

SIDE = 256
SIZE = SIDE * SIDE
TILE = (1, SIDE, SIDE)
EMPTY = np.zeros((SIDE, SIDE), dtype=np.uint8)
META = ("image.json", "volume.zarr/.zarray", "volume.zarr/.zattrs")
COMMON = (
    "checkpoint",
    "sampling_um",
    "shape_yx",
    "reverse_z",
    "central_depth",
    "precision",
    "stride",
    "probabilities",
)


def require(ok, category):
    if not ok:
        raise ValueError(category)


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate_field")
    return obj


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def document(path):
    require(
        path.is_file() and not path.is_symlink() and path.stat().st_size <= 1_048_576,
        "metadata_file",
    )
    obj = json.loads(path.read_bytes(), object_pairs_hook=unique)
    require(type(obj) is dict, "metadata_type")
    canonical(obj)
    return obj


def digest(path):
    with path.open("rb") as f:
        h = sha256()
        for buf in iter(lambda: f.read(1 << 20), b""):
            h.update(buf)
        return h.digest()


def profile(root):
    image, desc, attrs = [document(root / name) for name in META]
    shape = desc["shape"]
    require(
        isinstance(shape, list)
        and len(shape) == 3
        and all(type(n) is int and n > 0 for n in shape),
        "shape",
    )
    depth, h, w = shape
    require(
        desc.get("zarr_format") == 2
        and desc["dtype"] == "|u1"
        and canonical(desc["chunks"]) == canonical(TILE)
        and desc["order"] == "C"
        and desc.get("dimension_separator", ".") == "."
        and desc.get("filters") is None
        and type(desc["fill_value"]) is int
        and desc["fill_value"] == 0,
        "zarr_v2_layout",
    )
    codec = desc["compressor"]
    require(
        codec["id"] == "blosc"
        and codec["cname"] == "zstd"
        and codec["clevel"] == 3
        and codec["shuffle"] == Blosc.BITSHUFFLE,
        "compression",
    )
    require(
        all(canonical(attrs[k]) == canonical(image[k]) for k in COMMON),
        "shared_metadata",
    )
    require(
        image["shape_yx"] == [h, w]
        and attrs["axes"] == ["z", "y", "x"]
        and attrs["spacing_um"] == [image["sampling_um"]] * 3
        and attrs["z_order"] == "same as input",
        "axis_metadata",
    )
    d = image["central_depth"]
    reverse = image["reverse_z"]
    require(
        type(reverse) is bool and type(d) is int and d in (16, 64) and depth >= d,
        "depth",
    )
    start = depth // 2 - d // 2
    if reverse:
        start = depth - start - d
    margin = int(d == 64)
    interval = (start + margin, start + d - margin)
    require(
        canonical(attrs["evaluated_z_interval"]) == canonical(interval), "z_interval"
    )
    folder = root / "volume.zarr"
    require(
        not folder.is_symlink()
        and not (getattr(folder, "is_junction", lambda: False)()),
        "linked_array",
    )
    limit = (depth, (h + SIDE - 1) // SIDE, (w + SIDE - 1) // SIDE)
    count = 0
    for item in folder.iterdir():
        if item.name in (".zattrs", ".zarray"):
            continue
        coord = item.name.split(".")
        require(
            len(coord) == 3
            and all(
                t.isascii() and t.isdigit() and t == str(int(t)) and int(t) < n
                for t, n in zip(coord, limit)
            )
            and item.is_file()
            and not item.is_symlink(),
            "chunk_name",
        )
        count += 1
    return (image, desc, attrs), tuple(shape), interval, count


def read_tile(path):
    try:
        size = path.stat().st_size
    except FileNotFoundError:
        return EMPTY, None, 0
    require(16 <= size <= SIZE + 16, "chunk_size")
    data = path.read_bytes()
    require(
        len(data) == size
        and int.from_bytes(data[4:8], "little") == SIZE
        and int.from_bytes(data[12:16], "little") == size,
        "chunk_header",
    )
    buf = blosc.decompress(data)
    require(len(buf) == SIZE, "chunk_length")
    return np.frombuffer(buf, np.uint8).reshape(SIDE, SIDE), sha256(data).digest(), size


def stats(total):
    return {"sites": total, "nonzero": [0, 0], "changed": 0, "max_abs": 0}


def accumulate(report, left, right):
    for index, array in enumerate((left, right)):
        report["nonzero"][index] += int(np.count_nonzero(array))
    changed = int(np.count_nonzero(left != right))
    report["changed"] += changed
    if changed:
        peak = int(np.max(np.abs(left.astype(np.int16) - right)))
        report["max_abs"] = max(report["max_abs"], peak)
    return changed


def png_stats(roots, h, w):
    paths = [p / "image.png" for p in roots]
    report = stats(h * w)
    report["digest_mismatch"] = int(digest(paths[0]) != digest(paths[1]))
    # These are trusted, operator-owned large images. Keep this override local.
    old = Image.MAX_IMAGE_PIXELS
    try:
        Image.MAX_IMAGE_PIXELS = None
        with (
            Image.open(paths[0], formats=["PNG"]) as a,
            Image.open(paths[1], formats=["PNG"]) as b,
        ):
            for im in (a, b):
                require(
                    im.size == (w, h) and im.mode == "L" and im.n_frames == 1,
                    "png_layout",
                )
                im.load()
            for y in range(0, h, 128):
                region = (0, y, w, min(y + 128, h))
                accumulate(
                    report, np.asarray(a.crop(region)), np.asarray(b.crop(region))
                )
    finally:
        Image.MAX_IMAGE_PIXELS = old
    return report


def volume_stats(roots, shape, interval, stored):
    depth, h, w = shape
    report = stats(math.prod(shape))
    report.update(
        stored_chunks=stored,
        logical_chunks=0,
        changed_chunks=0,
        digest_mismatch_chunks=0,
        one_absent_chunks=0,
        compressed_bytes=[0, 0],
        nonzero_planes=[0, 0],
        outside_interval_nonzero=[0, 0],
        outside_interval_nonzero_planes=[0, 0],
        outside_interval_planes=depth - (interval[1] - interval[0]),
    )
    for z in range(depth):
        previous = report["nonzero"].copy()
        for y in range(0, h, SIDE):
            for x in range(0, w, SIDE):
                key = f"{z}.{y // SIDE}.{x // SIDE}"
                (a, ha, sa), (b, hb, sb) = [
                    read_tile(p / "volume.zarr" / key) for p in roots
                ]
                report["logical_chunks"] += 1
                report["digest_mismatch_chunks"] += int(ha != hb)
                report["one_absent_chunks"] += int((ha is None) != (hb is None))
                report["compressed_bytes"][0] += sa
                report["compressed_bytes"][1] += sb
                if ha is None and hb is None:
                    continue
                n = accumulate(report, a[: h - y, : w - x], b[: h - y, : w - x])
                report["changed_chunks"] += int(n > 0)
        for i in (0, 1):
            count = report["nonzero"][i] - previous[i]
            report["nonzero_planes"][i] += int(count > 0)
            if not interval[0] <= z < interval[1]:
                report["outside_interval_nonzero"][i] += count
                report["outside_interval_nonzero_planes"][i] += int(count > 0)
    return report


def compare(left, right):
    roots = (Path(left), Path(right))
    (a, shape, interval, count1), (b, shape2, interval2, count2) = map(profile, roots)
    require(shape == shape2 and interval == interval2, "incompatible_extents")
    metadata = {
        key: canonical(x) == canonical(y)
        for key, x, y in zip(("png_json", "zarray", "zattrs"), a, b, strict=True)
    }
    meta_digest = sum(
        digest(roots[0] / name) != digest(roots[1] / name) for name in META
    )
    png = png_stats(roots, *shape[1:])
    volume = volume_stats(roots, shape, interval, [count1, count2])
    nonempty = [
        int(bool(x)) + int(bool(y)) for x, y in zip(png["nonzero"], volume["nonzero"])
    ]
    passed = (
        all(metadata.values())
        and not png["changed"]
        and not volume["changed"]
        and not any(volume["outside_interval_nonzero"])
    )
    return {
        "ok": passed,
        "metadata_equal": metadata,
        "metadata_digest_mismatches": meta_digest,
        "file_digest_mismatches": meta_digest
        + png["digest_mismatch"]
        + volume["digest_mismatch_chunks"],
        "nonempty_arrays": nonempty,
        "png": png,
        "volume": volume,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    blosc.set_nthreads(1)
    try:
        report = compare(args.reference, args.candidate)
    except Exception as exc:  # noqa: BLE001 - return only the failure type, never local paths.
        # Do not expose folder names, image values or metadata in diagnostics.
        print(json.dumps({"ok": False, "error": type(exc).__name__}))
        return 2
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    return int(not report["ok"])


if __name__ == "__main__":
    sys.exit(main())
