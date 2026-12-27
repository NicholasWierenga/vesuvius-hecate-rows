"""Recalculate selected native Rows totals from one public CSV.

This checks arithmetic only. It cannot authenticate the CSV or verify scores.
The original S timing total excludes later trials.
"""
import argparse
import csv
from decimal import Decimal
from pathlib import Path


UNITS = {name: unit for unit, names in {
    "s": "worker readback local interrupted accounted off_mains workers preparation check",
    "pixels": "width map", "rows": "height rows", "micrometres": "pitch",
    "planes": "planes scored_planes unscored_planes", "index": "first_scored_z last_scored_z",
    "row": "input_start input_stop core_start core_stop", "percent": "field_share",
    "positions": "volume scored_volume unscored_volume absent_sites",
    "values": "changed map_changed volume_changed", "byte_units": "max_abs_difference",
    "tile_pairs": "aligned_tiles matching_stored absent_both single_presence occupied_right occupied_bottom occupied_corner",
    "tiles": "stored_tiles", "keys": "present_keys absent_keys", "windows": "windows active",
    "groups": "groups", "calls": "calls",
}.items() for name in names.split()}

CARRY_FIELDS = {name: category for category, names in {
    "coverage": "map volume absent_sites",
    "agreement": "map_changed volume_changed max_abs_difference matching_stored absent_both single_presence",
    "elapsed": "check",
}.items() for name in names.split()}

EDGE_FIELDS = ("occupied_right", "occupied_bottom", "occupied_corner")


def _possible_coverage(w, h, planes, occupied, sites, unmatched, changes, *, edges=None):
    """Can the occupied tiles cover exactly this many valid, unpadded sites?"""
    cols, dx = divmod(int(w), 256)
    rows, dy = divmod(int(h), 256)
    # Classify the union by full tiles, right edge, bottom edge and corner.
    # After removing corner padding, the remaining loss is a multiple of 256.
    corners = range(planes + 1 if dx and dy else 1)
    rights = range(rows * planes + 1 if dx else 1)
    if edges is not None:
        # Count the union of locations stored in S or C. Both edge totals
        # include the doubly clipped corner. Here right and bottom exclude it.
        r, b, k = edges
        if k not in corners or r - k not in rights:
            return False
        corners, rights = (k,), (r - k,)
    for corner in corners:
        loss = occupied * 256**2 - sites - corner * (256**2 - dx * dy)
        if loss < 0 or loss % 256:
            continue
        for right in rights:
            bottom, rem = divmod(loss // 256 - right * (256 - dx), 256 - dy)
            full = occupied - corner - right - bottom
            if (rem or not 0 <= bottom <= (cols * planes if dy else 0)
                    or (edges is not None and bottom + corner != b)
                    or not 0 <= full <= rows * cols * planes):
                continue
            # Only unmatched tiles can differ. Give them the largest areas first.
            areas = [(65536, full), (256*dx, right), (256*dy, bottom), (dx*dy, corner)]
            left, capacity = unmatched, 0
            for area, count in sorted(areas, reverse=True):
                take = min(count, left)
                capacity += area * take
                left -= take
            if not left and changes <= capacity:
                return True
    return False


def _carry(v, w, h, depth, scored):
    c = {key: v["carry_check." + key] for key in CARRY_FIELDS}
    flat, volume, peak = c["map_changed"], c["volume_changed"], c["max_abs_difference"]
    if (c["map"] != w*h or c["volume"] != w*h*depth or flat > c["map"] or volume > c["volume"]
            or peak > 255 or bool(peak) != bool(flat + volume) or not c["check"]):
        raise ValueError("Whole-field comparison counts or duration disagree")
    grid = ((w + 255) // 256) * ((h + 255) // 256)
    stored_s, stored_c = v["S.stored_tiles"], v["C.stored_tiles"]
    absent, single, matched = c["absent_both"], c["single_presence"], c["matching_stored"]
    occupied = grid * depth - absent
    both = stored_s + stored_c - occupied  # Both stored, possibly with different encodings.
    sites = c["volume"] - c["absent_sites"]
    edges = None
    if any(k.startswith("edge_check.") for k in v):
        edges = tuple(int(v["edge_check." + name]) for name in EDGE_FIELDS)
    if (not matched <= both <= min(stored_s, stored_c) or single != occupied - both
            or occupied > grid * scored or sites < volume
            or not _possible_coverage(w, h, int(scored), int(occupied), int(sites),
                                      int(occupied - matched), int(volume), edges=edges)):
        raise ValueError("Whole-field storage or omitted-site counts disagree")
    # Equal payloads must share a feasible byte subtotal. The comparator admits
    # 16 through 65,552 encoded bytes for every stored 256-square uint8 tile.
    least, most = 16 * matched, 65552 * matched
    for arm in ("S", "C"):
        extra = v[arm + ".stored_tiles"] - matched
        size = v[arm + ".tile_bytes"]
        least = max(least, size - 65552 * extra)
        most = min(most, size - 16 * extra)
    if least > most:
        raise ValueError("Matching tile byte totals disagree")
    lines = (f"Full S/C changes = {flat:,} map and {volume:,} volume values. Maximum byte difference = {peak}.",
             f"Tiles with equal digests = {matched:,}, differing digests = {both-matched:,}, "
             f"one present = {single:,}, both absent = {absent:,}.")
    if edges is not None:
        r, b, k = edges
        lines += (f"Clipped tiles stored in either arm = {r:,} right, {b:,} bottom, {k:,} in both edges. "
                  f"Joint omissions cover {c['absent_sites']:,} positions excluding padding.",)
    return lines


def describe(rows):
    if isinstance(rows, csv.DictReader):
        names = [name.strip() for name in rows.fieldnames or ()]
        if not names or "" in names or len(set(names)) != len(names):
            raise ValueError("Missing or duplicate column names")
    try:
        return _describe(rows)
    except (KeyError, ArithmeticError, TypeError) as exc:
        raise ValueError("Missing or invalid summary field") from exc


def _describe(rows):
    v = {}
    bands = ("M_first", "M_center", "M_last")
    for row in rows:
        if None in row or None in row.values():
            raise ValueError("CSV row has a different number of columns than the header")
        if row["scope"] not in ("S", "C", "M", "field", "comparison", "carry_check", "edge_check", *bands):
            continue
        key = row["scope"] + "." + row["metric"]
        if row["scope"] == "carry_check":
            if row["metric"] not in CARRY_FIELDS or CARRY_FIELDS[row["metric"]] != row["category"]:
                raise ValueError(f"Unexpected carry comparison field or category for {key}")
        if row["scope"] == "edge_check":
            if row["metric"] not in EDGE_FIELDS or row["category"] != "coverage":
                raise ValueError(f"Unexpected clipped-edge field or category for {key}")
        n = Decimal(row["value"])
        if key in v or not n.is_finite() or n < 0:
            raise ValueError(f"Duplicate or invalid {key}")
        unit = "bytes" if key.endswith(("_bytes", "_peak")) else UNITS.get(row["metric"])
        if unit and row["unit"] != unit:
            raise ValueError(f"Expected {unit} for {key}")
        if row["unit"] not in ("s", "percent", "micrometres") and n != int(n):
            raise ValueError(f"Fractional count for {key}")
        v[key] = n

    w, h, depth = v["field.width"], v["field.height"], v["field.planes"]
    scored = v["field.last_scored_z"] - v["field.first_scored_z"] + 1
    # Forward fine profile. The two outer planes of the central 64 are unscored.
    if (depth < 64 or v["field.first_scored_z"] != (depth - 64) // 2 + 1 or scored != 62
            or scored != v["field.scored_planes"] or scored + v["field.unscored_planes"] != depth):
        raise ValueError("Depth counts disagree")
    previous = compared = inputs = tile_rows = 0
    for band in bands:
        a, low, high, b = [v[band + "." + k] for k in
                           ("input_start", "core_start", "core_stop", "input_stop")]
        if not previous <= a <= low < high <= b <= h or low % 256 or (high != h and high % 256):
            raise ValueError("Overlapping or invalid rows")
        if (v[band + ".map"] != (high - low) * w
                or v[band + ".volume"] != (high - low) * w * depth
                or v[band + ".changed"] > (high - low) * w * (depth + 1)):
            raise ValueError("Region totals disagree")
        compared += high - low
        tile_rows += (high - low + 255) // 256
        inputs += b - a
        previous = b
    if (compared != v["comparison.rows"] or compared * w != v["comparison.map"]
            or compared * w * depth != v["comparison.volume"]
            or round(100 * compared / h, 2) != v["comparison.field_share"]):
        raise ValueError("Comparison counts disagree")
    differences = sum(v[band + ".changed"] for band in bands)
    maximum = v["comparison.max_abs_difference"]
    if (differences != v["comparison.changed"] or maximum > 255
            or bool(differences) != bool(maximum)):
        raise ValueError("Decoded difference measurements disagree")
    if (v["comparison.scored_volume"] != compared * w * scored
            or v["comparison.unscored_volume"] != compared * w * (depth - scored)):
        raise ValueError("Compared depth counts disagree")
    aligned = tile_rows * ((w + 255) // 256) * depth
    if (aligned != v["comparison.aligned_tiles"]
            or v["comparison.matching_stored"] + v["comparison.absent_both"] != aligned):
        raise ValueError("Aligned storage counts disagree")
    # Three worker times rounded to hundredths, subtotal rounded to a whole second.
    times = [v[band + ".worker"] for band in bands]
    if (min(*times, v["M.preparation"], v["comparison.check"]) <= 0
            or abs(sum(times) - v["M.workers"]) > Decimal("0.515")
            or sum(v.get(band + ".off_mains", 0) for band in bands) > v["M.local"]
            or not 0 < v["M.workers"] <= v["M.local"]):
        raise ValueError("Reference durations disagree")

    # The native grid uses 128-pixel source chunks, 256-pixel patches and stride 128.
    nx, ny = (w + 127) // 128, (h + 127) // 128
    windows = (nx - 1) * (ny - 1)
    groups = (windows + 1) // 2
    carry = any(k.startswith(("C.", "carry_check.", "edge_check.")) for k in v)
    for arm in (("S", "C") if carry else ("S",)):
        a = {k.removeprefix(arm + "."): n for k, n in v.items() if k.startswith(arm + ".")}
        if w * h != a["map"] or w * h * depth != a["volume"]:
            raise ValueError("Full-field counts disagree")
        if (a["present_keys"] + a["absent_keys"] != nx * ny
                or a["present_keys"] * depth * 128**2 != a["source_bytes"]):
            raise ValueError("Source counts disagree")
        if (a["png_bytes"] + a["tile_bytes"] + a["metadata_bytes"] != a["stored_bytes"]
                or not 0 < a["stored_tiles"] <= ((w + 255) // 256) * ((h + 255) // 256) * scored):
            raise ValueError("Output counts disagree")
        if (windows != a["windows"] or groups != a["groups"] or a["calls"] > groups
                or not 0 < a["calls"] <= a["active"] <= min(windows, 2 * a["calls"])):
            raise ValueError("Invalid active windows or calls")
        if (min(a["worker_peak"], a["tree_peak"], a["worker"], a["readback"]) <= 0
                or a["worker"] + a["readback"] > a["local"] or a["off_mains"] > a["local"]):
            raise ValueError("Invalid peak or time")
    source, stored = v["S.source_bytes"], v["S.stored_bytes"]
    active, calls = v["S.active"], v["S.calls"]
    elapsed = v["S.local"]
    other = elapsed - v["S.worker"] - v["S.readback"]
    if not v["S.interrupted"] or elapsed + v["S.interrupted"] != v["S.accounted"]:
        raise ValueError("Attempt durations disagree")

    gib = 2**30
    lines = [
        f"Compared {compared:,} of {h:,} rows ({100*compared/h:.2f}%). Context used {inputs-compared:,} more rows.",
        f"Compared {compared*w:,} map pixels and {compared*w*depth:,} positions across {depth} planes ({scored} scored).",
        f"Reported changes in the three cores = {differences:,}, maximum absolute difference = {maximum}.",
        f"Source bodies {source/gib:.3f} GiB. Logical pair {w*h*(depth+1)/gib:.3f} GiB.",
        f"Stored pair {stored:,} bytes ({stored/gib:.3f} GiB), including {v['S.stored_tiles']:,} volume tiles.",
        f"Worker peak {v['S.worker_peak']/gib:.3f} GiB. Sampled tree peak {v['S.tree_peak']/gib:.3f} GiB.",
        f"Temporary blend files {v['S.blend_files_bytes']:,} bytes.",
        f"Planned {windows:,} windows in {groups:,} groups. Processed {active:,} windows in {calls:,} calls.",
        f"Completed S {elapsed} s = {v['S.worker']} worker + {v['S.readback']} readback + {other} other.",
        f"The two original S attempts in this table total {v['S.accounted']} s "
        f"({elapsed} completed + {v['S.interrupted']} interrupted).",
    ]
    if carry:
        lines.append("Rows vs carry, (S - C) / C. One completed run each, using displayed times.")
        for key, label in (("worker_peak", "Process peak"), ("tree_peak", "Sampled tree peak"),
                           ("worker", "Worker"), ("local", "Preflight through close")):
            s, c = v["S." + key], v["C." + key]
            pair = f"{s/gib:.3f} vs {c/gib:.3f} GiB" if key.endswith("_peak") else f"{s} vs {c} s"
            lines.append(f"{label} {pair} ({100*(s-c)/c:+.2f}%).")
        lines.append(f"Off mains {v['S.off_mains']} vs {v['C.off_mains']} s. No speed ranking or score verification.")
        lines.extend(_carry(v, w, h, depth, scored))
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("csv_file", nargs="?", type=Path,
                        default=Path(__file__).with_name("native-comparison.csv"),
                        help="native summary CSV, defaults to native-comparison.csv beside this script")
    args = parser.parse_args(argv)
    try:
        with args.csv_file.open(encoding="utf-8-sig", newline="") as stream:
            print(describe(csv.DictReader(stream, strict=True)))
    except (OSError, ValueError, csv.Error) as error:
        raise SystemExit(str(error)) from None


if __name__ == "__main__":
    main()
