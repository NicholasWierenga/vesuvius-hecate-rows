"""Estimate paired Hecate storage using dimensions or a local uint8 ZYX header.

Python 3.12 and NumPy. No checkpoint, Torch, Zarr package or pixel reads.
All byte counts are logical sizes. Estimates cannot guarantee a job fits in RAM.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

# Allow a release beside stream_core.py or a checkout with this file in refresh/.
HERE = Path(__file__).resolve().parent
if not (HERE / "stream_core.py").is_file() and HERE.name == "refresh":
    sys.path.insert(0, str(HERE.parent))
else:
    sys.path.insert(0, str(HERE))
from stream_core import Plan, SIDE


def dims(seq):
    if (not isinstance(seq, (tuple, list)) or len(seq) != 3
            or any(type(n) is not int or not 0 < n < 2**63 for n in seq)):
        raise ValueError("expected three positive Z Y X integers")
    return tuple(seq)


def inspect_header(path, array=None):
    """Read only one header in a trusted local directory. No payload validation."""
    if str(path).replace(chr(92), "/").startswith("//") or "://" in str(path):
        raise ValueError("use local files only")
    path = Path(path)
    if path.suffix == ".npy" and path.is_file():
        if array is not None:
            raise ValueError("--array requires a Zarr group")
        fmt = np.lib.format
        with path.open("rb", buffering=0) as f:
            version = fmt.read_magic(f)
            if version == (1, 0):
                shape, _, dtype = fmt.read_array_header_1_0(f)
            elif version == (2, 0):
                shape, _, dtype = fmt.read_array_header_2_0(f)
            else:
                raise ValueError("use NPY v1/v2 or --shape")
        if dtype != np.uint8:
            raise ValueError("expected uint8 NPY")
        return dims(shape), None, "npy"
    if array is None and not (path / ".zarray").is_file():
        array = "0"
    if array is not None:
        if not array or array in (".", "..") or any(c in array for c in "/\\:"):
            raise ValueError("supply one child array name or its directory directly")
        path = path / array
    with (path / ".zarray").open("rb") as f:
        raw = f.read(65537)
    if len(raw) > 65536:
        raise ValueError("oversized .zarray")
    meta = json.loads(raw)
    if (not isinstance(meta, dict) or meta.get("zarr_format") != 2
            or meta.get("dtype") not in ("|u1", "<u1", ">u1", "u1", "uint8")):
        raise ValueError("expected uint8 Zarr v2 array")
    return dims(meta.get("shape")), dims(meta.get("chunks"))[1], "zarr_v2"


def spill(h, p, step):
    """Exact carry tail, including the shifted final origin. At most P checks."""
    last = max(0, h-p)
    # For b<=last the spill depends only on (b-1) modulo step. Boundaries
    # are 256 apart, so the first step boundaries cover a complete period.
    count = min(last // SIDE, step)
    regular = max((p-1-(SIDE*k-1) % step for k in range(1, count+1)), default=0)
    final = h - SIDE*(last//SIDE+1)
    return max(regular, final)


def plan(shape, spacing, chunk_y=None, batch=1, stride=None, reverse=False):
    job = Plan(dims(shape), spacing, reverse, stride, batch)
    z, h, w = job.shape
    d, p = job.depth, job.side
    e = d - 2*job.margin
    if chunk_y is None:
        chunk_y = p  # Reader default for NPY.
    if type(chunk_y) is not int or chunk_y < 1:
        raise ValueError("chunk height must be positive")
    cy = min(h, chunk_y)
    stream = job.payload(cy)
    rows, cols = min(h, SIDE), min(w, SIDE)
    tail = spill(h, p, job.step)
    carry = dict(blend=4*(e+2)*min(h, SIDE+tail)*w, png=rows*w,
                 output_tile=e*rows*cols)
    # A dense accumulator can retire a full 256-row band even on coarse jobs.
    dense = dict(stream, blend=4*(e+2)*h*w, quantize=6*(e+2)*rows*cols)
    chunks = e*((h+SIDE-1)//SIDE)*((w+SIDE-1)//SIDE)
    sizes = {
        "paired_cli_logical_scratch": (4*d+9)*h*w,
        "stream_main": stream["blend"] + stream["pending"],
        "stream_planned_arrays": sum(stream.values()),
        "dense_main": dense["blend"] + dense["pending"],
        "dense_planned_arrays": sum(dense.values()),
        "carry_main": carry["blend"] + carry["png"],
        "carry_main_with_tile": sum(carry.values()),
        "volume_logical_uncompressed": z*h*w,
        "volume_max_padded_uncompressed": chunks*SIDE*SIDE,
        "volume_max_blosc_body_if_16_byte_overhead": chunks*(SIDE*SIDE+16),
    }
    return {
        "shape_zyx": job.shape, "spacing_um": spacing, "reader_rows": cy,
        "batch_size": batch, "stride": job.step, "reverse": reverse,
        "evaluated_z_interval": job.span, "carry_overlap_rows": tail,
        "max_stored_plane_chunks": chunks,
        "bytes": sizes, "MiB": {k: round(v/2**20, 3) for k,v in sizes.items()},
        "stream_arrays_bytes": stream, "dense_arrays_bytes": dense,
        "carry_buffers_bytes": carry,
        "scope": [
            "Paired one-pass CLI scratch includes PNG staging. Streaming and carry need no dense blend files.",
            "Main buffers include pending bytes. Carry omits shared arrays and arithmetic workspace.",
            "Array estimates exclude model, GPU, codec buffers, OS cache and runtime. No RSS or OOM guarantee.",
            "Padded output counts every evaluated plane tile. Blosc estimate assumes at most 16 extra bytes per chunk.",
            "Allow extra space for PNG, metadata and filesystem overhead. Header inspection does not validate payloads.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--shape", type=int, nargs=3, metavar=("Z", "Y", "X"))
    src.add_argument("--input", help="trusted local NPY v1/v2 or Zarr v2 array/group")
    parser.add_argument("--array", help="child array of a Zarr group (default 0)")
    parser.add_argument("--chunk-y", type=int, help="with --shape, default to NPY reader height")
    parser.add_argument("--spacing-um", type=float, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--stride", type=int)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    try:
        if args.input is not None:
            if args.chunk_y is not None:
                parser.error("--chunk-y requires --shape")
            shape, cy, source = inspect_header(args.input, args.array)
        else:
            if args.array is not None:
                parser.error("--array requires --input")
            shape, cy, source = args.shape, args.chunk_y, "dimensions"
        answer = plan(shape, args.spacing_um, cy, args.batch_size, args.stride, args.reverse)
    except (OSError, ValueError, EOFError, RecursionError) as exc:
        parser.error(str(exc))
    print(json.dumps(dict(source=source, **answer), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
