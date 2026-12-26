"""Read paired Hecate head bytes at explicit, zero-based X Y pixels."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import zarr


class QueryError(ValueError):
    """Diagnostic safe to show without disclosing file contents or coordinates."""


def require(condition, message):
    if not condition:
        raise QueryError(message)


def parse(text):
    def distinct(pairs):
        result = dict(pairs)
        require(len(result) == len(pairs), "duplicate JSON key")
        return result
    return json.loads(text, object_pairs_hook=distinct)


def metadata(root):
    side = parse((root / "image.json").read_bytes())
    folder = root / "volume.zarr"
    spec = parse((folder / ".zarray").read_bytes())
    attr = parse((folder / ".zattrs").read_bytes())
    require(all(isinstance(obj, dict) for obj in (side, spec, attr)), "invalid metadata")
    common = ("checkpoint", "shape_yx", "sampling_um", "central_depth",
              "stride", "precision", "probabilities", "reverse_z")
    require(all(json.dumps(side[k]) == json.dumps(attr[k]) for k in common),
            "PNG and volume metadata disagree")
    nz, h, w = spec["shape"]
    require(all(type(v) is int and v > 0 for v in (nz, h, w)), "invalid shape")
    require(spec["zarr_format"] == 2 and spec["dtype"] == "|u1" and spec["fill_value"] == 0
            and spec["chunks"] == [1, 256, 256] and spec["order"] == "C"
            and spec.get("dimension_separator", ".") == "." and spec.get("filters") is None
            and spec["compressor"]["id"] == "blosc" and spec["compressor"]["cname"] == "zstd",
            "expected a paired local uint8 Zarr v2 export")
    depth, pitch, reverse = side["central_depth"], side["sampling_um"], side["reverse_z"]
    require(type(depth) is int and depth in (16, 64) and nz >= depth and type(reverse) is bool,
            "invalid depth or direction")
    nominal = 2.4 if depth == 64 else 9.6
    require(side["checkpoint"] == f"hecate_{nominal:.1f}um.pth" and side["precision"] in ("bf16", "fp32")
            and type(side["stride"]) is int and 1 <= side["stride"] <= 4 * depth
            and side["probabilities"] == "uint8 = round(255 * probability); no min-max scaling",
            "unknown head or scale")
    require(side["shape_yx"] == [h, w] and attr["axes"] == ["z", "y", "x"]
            and attr["z_order"] == "same as input" and attr["spacing_um"] == [pitch] * 3
            and type(pitch) in (float, int) and abs(pitch / nominal - 1) <= 0.02,
            "unexpected geometry")
    start = (nz - depth) // 2
    if reverse:
        start = nz - start - depth
    margin = int(depth == 64)
    lo, hi = attr["evaluated_z_interval"]
    require(type(lo) is type(hi) is int and (lo, hi) == (start + margin, start + depth - margin)
            and attr["outside_evaluated_z"] == "zero; not evaluated"
            and attr["background"] == "empty CT columns zeroed; no intensity threshold",
            "invalid evaluated interval or fill policy")
    return (nz, h, w), pitch, reverse, lo, hi


def profiles(bundle, points, reference_z=None):
    """Return a JSON-ready object. Optional support is caller-supplied CT evidence."""
    root = Path(bundle)
    shape, pitch, reverse, lo, hi = metadata(root)
    nz, h, w = shape
    require(reference_z is None or type(reference_z) is int and 0 <= reference_z < nz,
            "reference plane outside input")
    require(type(points) is list and points, "supply a nonempty list of points")
    coords, support = [], {}
    for p in points:
        require(type(p) is dict and {"x", "y"} <= p.keys() <= {"x", "y", "supported"},
                "each point needs x and y, with optional supported")
        x, y, known = p["x"], p["y"], p.get("supported")
        require(type(x) is type(y) is int and 0 <= x < w and 0 <= y < h, "invalid pixel")
        require(known is None or type(known) is bool, "supported must be true, false or null")
        if known is not None:
            require(support.get((x, y), known) == known, "conflicting support at one pixel")
            support[x, y] = known
        coords.append((x, y))

    unique = list(dict.fromkeys(coords))
    with (root / "image.png").open("rb") as source:
        # Lower bit depths can also be exposed by Pillow as mode L.
        header = source.read(26)
        require(header[12:16] == b"IHDR" and header[24:26] == bytes((8, 0)),
                "expected an 8-bit grayscale PNG")
        source.seek(0)
        with Image.open(source, formats=["PNG"]) as im:
            require(im.size == (w, h) and im.mode == "L" and im.n_frames == 1, "invalid head image")
            flat = [im.getpixel(xy) for xy in unique]
    # The saved array has already been returned to native Z order. Broadcast
    # (1,planes) and (points,1) for a single grouped coordinate selection.
    volume = zarr.open_array(root / "volume.zarr", mode="r", zarr_format=2)
    x, y = np.asarray(unique, dtype=np.intp).T
    z = np.arange(lo, hi)
    values = volume.vindex[z[None, :], y[:, None], x[:, None]]
    require(values.shape == (len(unique), len(z)), "unexpected selection shape")
    rows = {}
    for (x, y), pixel, column in zip(unique, flat, values, strict=True):
        known = support.get((x, y))
        if known is False:
            require(pixel == 0 and not column.any(), "unsupported pixel has nonzero head output")
        state = {True: "supported", False: "unsupported", None: "unknown"}[known]
        rows[x, y] = dict(x=x, y=y, column_support=state, head2d_u8=pixel,
                          head3d_u8=None if known is False else column.tolist())
    return dict(shape_zyx=list(shape), sampling_um=pitch, reverse_z=reverse,
                evaluated_z_interval=[lo, hi], z_native=z.tolist(), reference_z=reference_z,
                offset_planes=None if reference_z is None else (z - reference_z).tolist(),
                probability_divisor=255, points=[rows[k] for k in coords])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("bundle", type=Path, help="trusted, completed local paired output")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--xy", nargs=2, type=int, action="append", metavar=("X", "Y"),
                        help="zero-based PNG column and row, repeatable")
    source.add_argument("--points", help="JSON list of {x,y,supported?} objects, or - for stdin")
    parser.add_argument("--reference-z", type=int, help="native input plane for optional signed offsets")
    args = parser.parse_args(argv)
    try:
        if args.xy:
            points = [dict(x=x, y=y) for x, y in args.xy]
        else:
            points = parse(sys.stdin.read() if args.points == "-" else Path(args.points).read_bytes())
        result = profiles(args.bundle, points, args.reference_z)
    except QueryError as error:
        parser.error(str(error))
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, Image.DecompressionBombError):
        parser.error("check the local bundle, evaluated interval, pixels and support declarations")
    print(json.dumps(result, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    from numcodecs import blosc
    blosc.set_nthreads(1)
    with zarr.config.set({"async.concurrency": 1, "threading.max_workers": 1}):
        main()
