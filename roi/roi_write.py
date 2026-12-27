"""Save native-order ROI head bytes as independent Hecate Rows pairs."""
from dataclasses import replace
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace

import numpy as np

from hecate_rows import Rows, Sink, describe
from stream_core import SIDE


def _check_pair(plan, box, pair):
    nz, height, width = plan.shape
    if len(box) != 4 or any(type(v) is not int for v in box):
        raise ValueError("expected four integer box coordinates")
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError("empty or out-of-bounds region")
    h, w = y1 - y0, x1 - x0
    # Size limits for opening an individual pair in Depth Desk.
    if max(h, w) > 131072 or h * w > 384 * 1024**2 or nz >= 2**31:
        raise ValueError("region exceeds viewer dimensions")
    flat, deep = pair
    for a, shape in ((flat, (h, w)), (deep, (nz, h, w))):
        if not isinstance(a, np.ndarray) or a.dtype != np.uint8 or a.shape != shape:
            raise ValueError("expected matching uint8 YX and full-depth ZYX arrays")
    lo, hi = plan.span
    if deep[:lo].any() or deep[hi:].any():
        raise ValueError("nonzero value outside the evaluated Z interval")


def _save_pair(folder, plan, pair, args, write_png):
    flat, deep = pair
    # Changing just YX preserves the parent's native Z interval and direction.
    local = replace(plan, shape=deep.shape)
    sidecar, attrs = describe(local, args)
    folder.mkdir()
    sink = Sink(folder / "volume.zarr", local, attrs)
    lo, hi = local.span
    h, w = flat.shape
    for y in range(0, h, SIDE):
        for x in range(0, w, SIDE):
            sink.put(lo, y, x, deep[lo:hi, y:y+SIDE, x:x+SIDE])

    count = 0

    def rows():
        nonlocal count
        for row in flat:
            count += 1
            yield row.copy()

    png = folder / "image.png"
    write_png(Rows(flat.shape, rows()), png)
    if count != h or not png.is_file() or not png.stat().st_size:
        raise RuntimeError("incomplete PNG output")
    (folder / "image.json").write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")
    return sink.n, sink.size


def save_regions(plan, boxes, pairs, dest, *, precision, checkpoint, write_png, launch=None):
    """Stage and publish all pairs in request order under a fresh directory.

    Boxes are zero-based, half-open native (x0, y0, x1, y1). Each pair holds
    the final uint8 map and volume in increasing native Z order. The caller
    supplies the verified checkpoint path and the provider's PNG writer.
    Chunk and byte totals cover stored volume payloads, excluding metadata.
    """
    dest = Path(dest)
    if os.path.lexists(dest) or not dest.parent.is_dir():
        raise ValueError("use a new output directory with an existing parent")
    if not boxes or len(boxes) != len(pairs):
        raise ValueError("supply one pair per region and at least one region")
    if precision not in ("fp32", "bf16") or checkpoint.name != f"hecate_{plan.nominal:.1f}um.pth":
        raise ValueError("invalid precision or checkpoint for this spacing")
    if (type(plan.reverse) is not bool or type(plan.step) is not int
            or any(type(v) is not int for v in plan.shape)):
        raise ValueError("invalid parent shape, stride or direction")
    for box, pair in zip(boxes, pairs, strict=True):
        _check_pair(plan, box, pair)

    args = SimpleNamespace(precision=precision, checkpoint=checkpoint)
    index = dict(format="hecate-rows-roi-v1", parent_shape_zyx=list(plan.shape), regions=[])
    chunks = size = 0
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".pending-") as stage:
        root = Path(stage) / "regions"
        root.mkdir()
        for i, (box, pair) in enumerate(zip(boxes, pairs, strict=True), 1):
            name = f"region-{i:04d}"
            n, length = _save_pair(root / name, plan, pair, args, write_png)
            chunks += n
            size += length
            index["regions"].append(dict(bundle=name, box_xyxy=list(box)))
        (root / "index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
        if launch is not None:
            payload = json.dumps(launch, indent=2, allow_nan=False) + "\n"
            (root / "launch.json").write_text(payload, encoding="utf-8")
        if os.path.lexists(dest):
            raise FileExistsError("destination was created during export")
        root.rename(dest)
    return dict(regions=len(boxes), chunk_files=chunks, encoded_bytes=size)
