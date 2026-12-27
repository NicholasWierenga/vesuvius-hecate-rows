# SPDX-License-Identifier: MIT
"""Offline strip geometry for one native PHerc. 9B T2 export, before blank filtering."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cores import H, W, Band, group_pairs, require, starts

# Temporary writable map lengths in the public CLIs, per spatial site.
PER_SITE = {"paired": 265, "stock": 260}
MIB = 1 << 20
MARKS = 56


def bands(cap_height):
    """Balance ownership across as few calls as possible. See SPLIT.md."""
    require(type(cap_height) is int, "integer height required")
    ordinary = (cap_height - 384) // 256
    final = (cap_height - 346) // 256
    require(ordinary >= 1, "cap too small for the first independent crop")
    n = 1 + (max(0, MARKS - final) + ordinary - 1) // ordinary
    base, extra = divmod(MARKS, n)
    cursor = 0
    for i in range(n):
        # Give the last strip a spare group first. Its shifted edge saves 38 rows.
        count = base + int(i >= n - extra)
        origin = 256 * cursor
        cursor += count
        low = 0 if i == 0 else origin + 256
        high = H if i == n - 1 else cursor * 256 + 256
        stop = H if i == n - 1 else high + 128
        yield Band(f"{i:02}", origin, stop, low, high)


def describe(method="paired", map_mib=8192):
    """Plan independent full-width calls. Does not allocate, open or run a job."""
    require(method in PER_SITE, "choose paired or stock")
    require(type(map_mib) is int and map_mib > 0, "positive whole MiB required")
    row_bytes = PER_SITE[method] * W
    maximum = map_mib * MIB // row_bytes
    joined = Counter()
    rows = []
    next_row = 0
    nx = len(starts(W))
    for b in bands(maximum):
        height = b.stop - b.start
        require(height <= maximum and b.start % 128 == 0, "invalid crop")
        require(b.lo == next_row and b.lo % 256 == 0, "invalid core boundary")
        require(b.hi == H or b.hi % 256 == 0, "partial interior tile")
        next_row = b.hi
        # Compares every ordered pair intersecting the retained core, including
        # companions that fall outside it. No scores are read or recomputed.
        groups = list(group_pairs(b, H, W))
        joined.update(g for g, _, _ in groups)
        rows.append(dict(strip=b.name, input_y=[b.start, b.stop], keep_y=[b.lo, b.hi],
                         local_y=[b.lo - b.start, b.hi - b.start],
                         peak_map_bytes=height * row_bytes,
                         windows=nx * len(starts(height)),
                         needed_groups=len(groups)))
    full = nx * len(starts(H))
    require(next_row == H and set(joined) == set(range(full // 2)), "incomplete coverage")
    require(max(joined.values()) <= 2, "unexpected triple coverage")
    total = sum(s["windows"] for s in rows)
    return dict(method=method, map_mib=map_mib, width=W, height=H, pieces=len(rows),
                peak_map_bytes=max(s["peak_map_bytes"] for s in rows),
                input_rows=sum(b["input_y"][1] - b["input_y"][0] for b in rows),
                full_windows=full, windows=total, extra_windows=total - full,
                groups_needed_twice=sum(v == 2 for v in joined.values()),
                traversals_per_input=(2 if method == "stock" else 1), strips=rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--method", choices=tuple(PER_SITE), default="paired")
    p.add_argument("--map-mib", type=int, default=8192, help="temporary mapping cap per call in MiB")
    p.add_argument("--json", action="store_true", help="emit a structured plan")
    for option in ("--map-mib", "--method", "--json"):
        if sum(arg.partition("=")[0] == option for arg in sys.argv[1:]) > 1:
            p.error(f"Supply {option} only once")
    args = p.parse_args()
    try:
        plan = describe(args.method, args.map_mib)
    except ValueError as error:
        p.error(str(error))
    if args.json:
        print(json.dumps(plan, indent=2))
        return
    print(f"{plan['method']}   {plan['map_mib']} MiB cap   {plan['pieces']} inputs   {plan['input_rows']:,} rows   "
          f"{plan['peak_map_bytes'] / MIB:.2f} MiB maximum mapping length")
    print("Strip    Input Y           Keep Y            Keep within input  Windows")
    for s in plan["strips"]:
        spans = (f"[{s[k][0]}, {s[k][1]})" for k in ("input_y", "keep_y", "local_y"))
        print(f"{s['strip']:9}" + "".join(f"{span:18}" for span in spans) + str(s["windows"]))
    print(f"{plan['windows']:,} nominal windows per traversal, {plan['extra_windows']:,} extra. "
          f"Traversals per input = {plan['traversals_per_input']}.")
    print("Geometry only. This plan does not predict physical storage, memory, scores or speed.")


if __name__ == "__main__":
    main()
