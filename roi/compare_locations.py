"""Summarize local XY reuse across a trusted, complete set of overlapping regions."""
import argparse
import json
import sys
from contextlib import closing
from io import BytesIO
from itertools import combinations
from pathlib import Path

import numpy as np
import zarr
from numcodecs import blosc
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "profiles"))
from pair_data import MAX_VIEW
from regions import Regions


def coverage(boxes):
    """Count shared sites by multiplicity on a grid of box edges, never a parent raster."""
    xs = sorted({x for l, t, r, b in boxes for x in (l, r)})
    ys = sorted({y for l, t, r, b in boxes for y in (t, b)})
    count = np.zeros((len(ys)-1, len(xs)-1), np.int16)
    for l, t, r, b in boxes:
        count[ys.index(t):ys.index(b), xs.index(l):xs.index(r)] += 1
    area = np.outer(np.diff(ys), np.diff(xs))
    return {int(k): int(area[count == k].sum()) for k in np.unique(count) if k >= 2}


def read(root, group, move):
    info = group.manifest()
    rows = info["regions"]
    ids = range(len(rows))
    if move:
        if move[0] == move[1] or not all(1 <= k <= len(rows) for k in move):
            raise SystemExit("Use two distinct 1-based region numbers from this index.")
        ids = [k-1 for k in move]
    boxes = [rows[i]["box_xyxy"] for i in ids]
    lo, hi = info["evaluated_z_interval"]
    shared = coverage(boxes)
    moves = sum(k*(k-1)*n for k, n in shared.items())
    if move:
        moves //= 2
    sizes = [(r-l, b-t) for l, t, r, b in boxes]
    layers = hi-lo+1
    if (max(max(s) for s in sizes) > MAX_VIEW or layers*sum(w*h for w, h in sizes) > 64*2**20
            or moves*layers > 128*2**20):
        raise SystemExit("Use smaller regions or fewer overlaps. See LOCATIONS.md.")
    heads = []
    for i, (w, h) in zip(ids, sizes, strict=True):
        pair = group.pair(i)
        data = np.empty((layers, h, w), np.uint8)
        with Image.open(BytesIO(pair.map_png(0, 0, w, h, w, h))) as image:
            data[0] = np.asarray(image)
        path = root / info["regions"][i]["bundle"] / "volume.zarr"
        data[1:] = zarr.open_array(path, mode="r", zarr_format=2)[lo:hi]
        heads.append(data)
    group.manifest()  # Recheck the stationary metadata after access.
    return boxes, heads, shared, moves, hi-lo, info["generated"]


def percent(n, d):
    return f"{n/d:.2%}" if d else None


def compare(root, move=None):
    with closing(Regions(root)) as group:
        boxes, heads, shared, moves, depth, generated = read(Path(root), group, move)
    directions = 1 if move else 2
    checked = denied = same = 0
    outcomes = np.zeros(4, np.int64)
    hist = np.zeros((2, 256), np.int64)
    for i, j in combinations(range(len(boxes)), 2):
        a, b = boxes[i], boxes[j]
        x, y = max(a[0], b[0]), max(a[1], b[1])
        r, bot = min(a[2], b[2]), min(a[3], b[3])
        if x >= r or y >= bot:
            continue
        n = (r-x)*(bot-y)
        first = heads[i][:, y-a[1]:bot-a[1], x-a[0]:r-a[0]]
        second = heads[j][:, y-b[1]:bot-b[1], x-b[0]:r-b[0]]
        if not np.array_equal(first, second):
            raise SystemExit("Translated overlap mismatch. No displacement statistics reported.")
        checked += n
        if a[:2] == b[:2]:
            same += directions*n
            continue
        for src, dst in ((i, j), (j, i))[:directions]:
            sx, sy = boxes[src][:2]
            dx, dy, dr, db = boxes[dst]
            # Source-local coordinates must still fit the destination. Never clamp.
            right, bottom = min(r, sx+dr-dx), min(bot, sy+db-dy)
            denied += n - max(0, right-x)*max(0, bottom-y)
            if right <= x:
                continue
            for top in range(y, bottom, 64):
                end = min(top+64, bottom)
                wanted = heads[dst][:, top-dy:end-dy, x-dx:right-dx]
                copied = heads[dst][:, top-sy:end-sy, x-sx:right-sx]
                diff = np.subtract(wanted, copied, dtype=np.int16)
                np.abs(diff, out=diff)
                for counts, values in zip(hist, (diff[0], diff[1:]), strict=True):
                    counts += np.bincount(values.ravel(), minlength=256)
                change = (diff[0] != 0).astype(np.uint8) + 2*np.any(diff[1:], axis=0)
                outcomes += np.bincount(change.ravel(), minlength=4)
    neither, flat, profile, both = map(int, outcomes)
    valid = moves-denied-same
    total = hist.sum(axis=1).tolist()
    changed = hist[:, 1:].sum(axis=1).tolist()
    if (checked*directions != moves or int(outcomes.sum()) != valid or total != [valid, valid*depth]
            or changed[0] != flat+both or not profile+both <= changed[1] <= (profile+both)*depth):
        raise RuntimeError("Inconsistent move counts")
    return {
        "generated": generated, "one_way": bool(move), "scored_planes": depth,
        "shared_pixels": sum(shared.values()),
        "pixels_by_multiplicity": shared, "matched_unordered": checked, "directed_moves": moves,
        "out_of_bounds": denied, "same_address": same, "displaced_in_bounds": valid,
        "map_changed": flat+both, "profile_changed": profile+both, "either_changed": valid-neither,
        "only_map_changed": flat, "neither_changed": neither,
        "profile_changed_given_equal_map": {"numerator": profile, "denominator": neither+profile,
                                            "rate": percent(profile, neither+profile)},
        "total_bytes": {"map": total[0], "depth": total[1]},
        "changed_bytes": {"map": changed[0], "depth": changed[1]},
        "depth_bytes_changed_rate": percent(changed[1], total[1]),
        "bins": ["0", "1", "2-4", "5-15", "16-63", "64-255"],
        "absolute_difference": dict(zip(("map", "depth"), np.add.reduceat(
            hist, [0, 1, 2, 5, 16, 64], axis=1).tolist(), strict=True)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("regions", help="complete local directory containing index.json")
    parser.add_argument("--move", nargs=2, type=int, metavar=("FROM", "TO"),
                        help="only this direction, using 1-based region numbers")
    args = parser.parse_args()
    blosc.set_nthreads(1)
    try:
        with zarr.config.set({"async.concurrency": 1, "threading.max_workers": 1}):
            result = compare(args.regions, args.move)
    except Exception:  # noqa: BLE001 - backend errors can disclose paths or coordinates
        raise SystemExit("Cannot check this local region set. Verify the export and dependencies.") from None
    print(json.dumps(result, indent=2, allow_nan=False))
