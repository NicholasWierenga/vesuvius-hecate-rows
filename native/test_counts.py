"""Optional negative controls. Only the in-memory copies of the public rows change."""
from contextlib import redirect_stderr, redirect_stdout
import csv
from io import StringIO
from itertools import product
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
from read_counts import describe, main, _possible_coverage

with (here / "native-comparison.csv").open(encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))
original = describe(rows)

if describe(rows[:74]) != original.split("\nRows vs carry", 1)[0]:
    raise AssertionError("Historical Rows and three-region figures changed")
if "two original S attempts in this table" not in original:
    raise AssertionError("Unclear S timing scope")

# DictReader silently overwrites an earlier value under the same column name.
try:
    describe(csv.DictReader(["value,value\n", "123,456\n"]))
except ValueError as error:
    if "duplicate column" not in str(error):
        raise
else:
    raise AssertionError("Accepted duplicate column names")

for args, code in [(["--help"], 0), (["--he"], 2), (["--unknown"], 2),
                   ([str(here / "native-comparison.csv")] * 2, 2)]:
    out, err = StringIO(), StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        try:
            main(args)
        except SystemExit as stop:
            if stop.code != code:
                raise AssertionError(f"Wrong status for {args}")
        else:
            raise AssertionError(f"Expected argument handling for {args}")
    if code == 0 and "arithmetic only" not in " ".join(out.getvalue().split()):
        raise AssertionError("Missing help or scope")
    if code and (out.getvalue() or not err.getvalue()):
        raise AssertionError("Invalid arguments must produce only a diagnostic")

bad_values = [
    ("comparison.changed", "1"), ("M_first.changed", "1"), ("comparison.max_abs_difference", "1"),
    ("M_center.map", "123"), ("comparison.scored_volume", "1"), ("comparison.absent_both", "0"),
    ("M_center.core_stop", "8000"), ("comparison.rows", "2394"),
    ("field.last_scored_z", "85"), ("S.stored_bytes", "944459745"),
    ("S.metadata_bytes", "0"), ("S.source_bytes", "0"), ("S.calls", "9406"),
    ("S.stored_tiles", "298469"), ("S.accounted", "3857"), ("S.tree_peak", "NaN"),
    ("C.worker_peak", "0"), ("C.worker", "0"), ("C.readback", "1300"),
    ("C.stored_bytes", "1"), ("S.off_mains", "4000"), ("M.workers", "1199"),
    ("M.local", "1197"), ("M_last.worker", "0"), ("S.worker", "3000"),
    ("M.preparation", "0"), ("comparison.check", "0"), ("M_center.off_mains", "1300"),
    ("S.worker", ""), ("C.readback", "not numeric"),
    ("carry_check.map", "311713541"), ("carry_check.volume", "33976776077"),
    ("carry_check.absent_sites", "20020684687"), ("carry_check.absent_sites", "0"),
    ("carry_check.absent_both", "311673"), ("carry_check.single_presence", "1"),
    ("carry_check.matching_stored", "213053"), ("carry_check.check", "0"),
    ("carry_check.map_changed", "1"), ("carry_check.volume_changed", "0.5"),
    ("carry_check.max_abs_difference", "1"),
]
cases = [{target: {"value": wrong}} for target, wrong in bad_values]
cases += [{f"{arm}.active": {"value": "0"}, f"{arm}.calls": {"value": "0"}}
          for arm in ("S", "C")]
cases += [
    {"field.first_scored_z": {"value": "24"}, "field.last_scored_z": {"value": "85"}},
    {"comparison.aligned_tiles": {"value": "54281"}, "comparison.absent_both": {"value": "38128"}},
    {"carry_check.map_changed": {"value": "311713543"}, "carry_check.max_abs_difference": {"value": "1"}},
    {"carry_check.map_changed": {"value": "1"}, "carry_check.max_abs_difference": {"value": "256"}},
    {"carry_check.volume_changed": {"value": "1"}, "carry_check.max_abs_difference": {"value": "1"}},
    {"carry_check.volume_changed": {"value": "65537"}, "carry_check.max_abs_difference": {"value": "1"},
     "carry_check.matching_stored": {"value": "213051"}},
    {"C.tile_bytes": {"value": "944459746"}, "C.stored_bytes": {"value": "966446651"}},
]
cases += [{key: {"unit": wrong}} for key, wrong in (
    ("S.worker", "ms"), ("C.tree_peak", "MiB"), ("comparison.rows", "pixels"),
    ("M_first.core_stop", "rows"), ("S.calls", "windows"), ("comparison.field_share", "s"))]
for edits in cases:
    sample = [dict(r) for r in rows]
    for target, changes in edits.items():
        next(r for r in sample if r["scope"] + "." + r["metric"] == target).update(changes)
    try:
        describe(sample)
    except ValueError:
        continue
    raise AssertionError(f"Accepted inconsistent {edits}")

# A consistent nonzero difference should be visible even when total coverage is unchanged.
modified = [dict(r) for r in rows]
for r in modified:
    if r["scope"] + "." + r["metric"] in {
        "M_center.changed", "comparison.changed", "comparison.max_abs_difference"
    }:
        r["value"] = "1"
if "changes in the three cores = 1, maximum absolute difference = 1." not in describe(modified):
    raise AssertionError("A reported difference was hidden")

# Extra experiments are outside the Rows figures.
if original != describe(rows + [dict(rows[0], scope="other_experiment")]):
    raise AssertionError("Unrelated rows changed the report")
if "Rows vs carry" in describe(r for r in rows if r["scope"] not in ("C", "carry_check", "edge_check")):
    raise AssertionError("Invented carry data")
modified = [dict(r) for r in rows]
worker = next(r["value"] for r in rows if r["scope"] == "S" and r["metric"] == "worker")
next(r for r in modified if r["scope"] == "C" and r["metric"] == "worker")["value"] = worker
if f"Worker {worker} vs {worker} s (+0.00%)" not in describe(modified):
    raise AssertionError("Expected equal worker times")


def reject(sample):
    try:
        describe(sample)
    except ValueError:
        return
    raise AssertionError("Accepted an incomplete or malformed carry comparison")


# A comma inside the final quoted field is valid. A comma after it adds a column.
fixture = StringIO()
writer = csv.DictWriter(fixture, fieldnames=list(rows[0]))
writer.writeheader()
writer.writerows(rows)
prefix = "coverage,unrelated,example,1,pixels,,"
def extra_row(suffix):
    return csv.DictReader(StringIO(fixture.getvalue() + prefix + suffix + "\n"), strict=True)

if describe(extra_row(',"first line,\nsecond line,"')) != original:
    raise AssertionError("Quoted commas or newlines changed the report")
for suffix in ("", ',"note",', ",note,extra"):
    reject(extra_row(suffix))


for scope in ("C", "carry_check"):
    reject(r for r in rows if r["scope"] != scope)
for r in rows:
    if r["scope"] == "carry_check":
        rest = [x for x in rows if x is not r]
        reject(rest)
        reject(rows + [r])
        reject(rest + [dict(r, unit="wrong")])
        reject(rest + [dict(r, category="wrong")])
        reject(rows + [dict(r, metric=r["metric"] + "_typo")])
        reject(rest + [dict(r, scope="carry_chek")])


def changed(edits):
    sample = [dict(r) for r in rows]
    for r in sample:
        key = r["scope"] + "." + r["metric"]
        if key in edits:
            r["value"] = str(edits[key])
    return describe(sample)


if "Full S/C changes = 1 map and 0 volume" not in changed({
        "carry_check.map_changed": 1, "carry_check.max_abs_difference": 255}):
    raise AssertionError("Hidden map difference")
if "differing digests = 1" not in changed({"carry_check.matching_stored": 213051}):
    raise AssertionError("Hidden encoding difference")
if "Full S/C changes = 0 map and 1 volume" not in changed({
        "C.stored_tiles": 213051, "C.tile_bytes": 944459645, "C.stored_bytes": 966446550,
        "carry_check.matching_stored": 213051, "carry_check.single_presence": 1,
        "carry_check.volume_changed": 1, "carry_check.max_abs_difference": 1}):
    raise AssertionError("Hidden one-sided tile difference")

# The optional clipped-edge profile is complete or absent. Missing edges
# preserve the earlier arithmetic, including a possible nonzero comparison.
base = [r for r in rows if r["scope"] != "edge_check"]
edges = [dict(scope="edge_check", category="coverage", metric="occupied_" + name,
              value=str(value), unit="tile_pairs")
         for name, value in (("right", 1490), ("bottom", 0), ("corner", 0))]
expected = describe(base)
with_edges = describe(base + edges)
if not (with_edges.startswith(expected + "\n") and
        "20,020,684,686 positions excluding padding" in with_edges):
    raise AssertionError("Incorrect union or omission count")
for scope in ("C", "carry_check"):
    reject([r for r in base if r["scope"] != scope] + edges)
reject([r for r in base if r["scope"] not in ("C", "carry_check")] + edges)
for edge in edges:
    rest = base + [r for r in edges if r is not edge]
    reject(rest)
    reject(base + edges + [edge])
    for bad in (dict(unit="tiles"), dict(category="agreement"), dict(metric="unexpected"),
                dict(value="0.5"), dict(value="NaN"), dict(value="-1"),
                dict(value=str(int(edge["value"]) + 1))):
        reject(rest + [dict(edge, **bad)])

# A tile unique to each arm makes the union larger than either storage count.
union = {"matching_stored": 213051, "single_presence": 2, "absent_both": 311673,
         "absent_sites": 20020684686 - 256*239, "volume_changed": 2, "max_abs_difference": 1}
mixed = [dict(r, value=str(union[r["metric"]]))
         if r["scope"] == "carry_check" and r["metric"] in union else r for r in base]
reject(mixed + edges)
if "1,491 right" not in describe(mixed + [dict(edges[0], value="1491"), *edges[1:]]):
    raise AssertionError("Union incorrectly treated as one arm")

# The same union size and valid area can have different clipped counts. The
# supplied class counts also restrict how many changed values are possible.
args = (21231, 14682, 62, 213052, 13956091392, 211563)
limit = 211562 * 65536 + 256 * 239
if (not _possible_coverage(*args, limit, edges=(1490,0,0))
        or _possible_coverage(*args, limit+1, edges=(1490,0,0))
        or not _possible_coverage(*args, limit+1, edges=(1324,17,0))):
    raise AssertionError("Untied clipped coverage and change capacity")

# Independently label every tile absent, matching or unmatched on tiny grids.
for w, h in ((257, 258), (512, 300), (300, 512), (512, 512)):
    xy = list(product((0, 256), repeat=2))
    sizes = [min(w-x, 256) * min(h-y, 256) for x, y in xy]
    maximum = {}
    by_edge = {}
    for flags in product((0, 1, 2), repeat=4):
        key = (4 - flags.count(0), sum(a for f, a in zip(flags, sizes) if f), flags.count(2))
        limit = sum(a for f, a in zip(flags, sizes) if f == 2)
        maximum[key] = max(maximum.get(key, 0), limit)
        locations = [(x+256 > w, y+256 > h) for f,(x,y) in zip(flags,xy) if f]
        totals = (sum(x for x,y in locations), sum(y for x,y in locations),
                  sum(x and y for x,y in locations))
        by_edge[key,totals] = max(by_edge.get((key,totals),0),limit)
    for (key,totals), limit in by_edge.items():
        if (not _possible_coverage(w,h,1,*key,limit,edges=totals)
                or _possible_coverage(w,h,1,*key,limit+1,edges=totals)):
            raise AssertionError("Explicit clipped tile capacity disagrees")
    for key, limit in maximum.items():
        if not _possible_coverage(w, h, 1, *key, limit) or _possible_coverage(w, h, 1, *key, limit + 1):
            raise AssertionError("Clipped tile capacity disagrees")
print("Count, timing, carry comparison, historical table and clipped-edge checks passed.")
