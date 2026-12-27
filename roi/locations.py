"""Recompute the public overlap geometry and check the aggregate tables in LOCATIONS.md."""
from collections import Counter
from itertools import permutations
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from cases import FIELDS, rectangles


def check(ok, message):
    if not ok:
        raise ValueError(message)


def geometry(field):
    """Visit only the common half-open rectangle for each ordered pair."""
    boxes = rectangles(field)
    visits = Counter()
    directions = wrong = 0
    for source, destination in permutations(boxes, 2):
        sx, sy, sr, sb = source
        dx, dy, dr, db = destination
        xs = range(max(sx, dx), min(sr, dr))
        ys = range(max(sy, dy), min(sb, db))
        if not xs or not ys:
            continue
        directions += 1
        for y in ys:
            for x in xs:
                visits[x, y] += 1
                u, v = x - sx, y - sy
                target = u + sx - dx, v + sy - dy
                check(target == (x - dx, y - dy), "Address translation failed")
                if 0 <= u < dr - dx and 0 <= v < db - dy and (u, v) != target:
                    wrong += 1

    # A site in k boxes contributes k * (k - 1) directed moves.
    check(len(boxes) == 7 and directions == 6, "Unexpected overlap count")
    check(Counter(visits.values()) == {2: 16_640, 6: 1_536}, "Unexpected site counts")
    check(wrong == visits.total(), "Some local copies were invalid or stayed on target")
    lo, hi = field.expected["scored_z"]
    return len(visits), wrong, wrong * (hi - lo)


def tables():
    """Use the guide itself as the only source of measured aggregates."""
    rows = {}
    for line in (HERE / "LOCATIONS.md").read_text(encoding="utf-8").splitlines():
        if line.startswith("|"):
            key, *cells = (s.strip() for s in line.rstrip().strip("|").split("|"))
            if not key.startswith("-"):
                check(key not in rows, f"Repeated row {key}")
                rows[key] = cells
    check(rows["Directed moves"] == ["Field A", "Field B"], "Unexpected field order")
    check(rows["Absolute byte difference"] == ["A map", "B map", "A depth", "B depth"],
          "Unexpected score columns")
    return rows


def main():
    results = [geometry(field) for field in FIELDS.values()]
    check(len(results) == 2, "Expected two public cases")
    sites, moves, _ = results[0]
    print(f"Each field has {sites:,} shared pixels and {moves:,} directed moves.")
    print("Every unchanged local address selects a different pixel inside the destination.")
    rows = tables()

    def numbers(key, width=2):
        values = [int(s.replace(",", "")) for s in rows[key]]
        check(len(values) == width and min(values) >= 0 and rows[key] == [f"{v:,}" for v in values],
              f"Invalid counts in {key}")
        return values

    total = numbers("Total bytes", 4)
    changed = numbers("Changed bytes", 4)
    check(total[:2] == [moves, moves], "Map totals disagree with the geometry")
    # Compare both scored extents without assigning a preset name to a field label.
    check(sorted(total[2:]) == sorted(r[2] for r in results), "Scored depth totals disagree")
    planes = numbers("Scored planes per move")
    check(total[2:] == [moves*n for n in planes], "Scored planes disagree with depth totals")
    rates = [f"{c/n:.2%}" for c, n in zip(changed[2:], total[2:], strict=True)]
    check(rows["Depth bytes changed"] == rates, "Depth byte rates disagree")
    bins = [numbers(k, 4) for k in ("0", "1", "2–4", "5–15", "16–63", "64–255")]
    for j, counts in enumerate(zip(*bins)):
        check(sum(counts) == total[j] and sum(counts[1:]) == changed[j],
              f"Difference bins disagree in column {j + 1}")

    conditional = []
    for i, label in enumerate(("A", "B")):
        flat = numbers("Map changed")[i]
        profile = numbers("Profile changed")[i]
        either = numbers("Either changed")[i]
        check(flat == changed[i] and either + numbers("Neither changed")[i] == moves,
              f"Move totals disagree in field {label}")
        check(profile + numbers("Only map changed")[i] == either, "Profile totals disagree")
        check(max(flat, profile) <= either <= flat + profile, "Impossible overlap of changes")
        check(profile <= changed[i + 2] <= profile * (total[i + 2] // moves),
              f"Profile and depth counts disagree in field {label}")
        only = either - flat
        equal = moves - flat
        rate = f"{only:,} / {equal:,} ({only/equal:.2%})" if equal else "undefined"
        conditional.append(rate)
        print(f"Field {label}   Profile changed given equal map   {rate}")
        print(f"          {planes[i]} scored planes per move, {rates[i]} of depth bytes changed")
    check(conditional == rows["Profile changed given equal map"], "Conditional rates disagree")
    print("PASS  Geometry recomputed and aggregate arithmetic checked. No field scores read.")


if __name__ == "__main__":
    if len(sys.argv) != 1:
        raise SystemExit("This checks the published tables. For local scores use roi/compare_locations.py REGION_SET.")
    try:
        main()
    except KeyError as error:
        key = error.args[0].replace("–", "-")
        sys.exit(f"Check failed. Missing table row '{key}'.")
    except ValueError as error:
        sys.exit(f"Check failed. {error}")
