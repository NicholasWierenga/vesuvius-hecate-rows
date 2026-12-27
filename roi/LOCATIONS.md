# Keep the same pixel across regions

**Equal map bytes can hide different depth profiles.** We intentionally reused local coordinates to measure this effect. No operator mistakes were measured.
In [Depth Desk](../profiles/DESK.md#open-a-region-set), use **Matches** to
keep the prepared parent XY and native render Z. Confirm the active region.
A gap has no score. **Go** keeps the previous selection without snapping
to a nearby pixel. Opening a disjoint region selects its center.

In separate viewers, translate each axis using the box's top-left origin.

```text
destination local = source local + source origin - destination origin
```

## Generated rosettes

Run these commands from the checkout root with Python 3.12 and the
[demo packages](../requirements-demo.txt). Use a new folder for the
[generated example](EXAMPLE.md#stay-on-the-same-parent-pixel).

```sh
python -I -B roi/example.py rosettes
python -I -B roi/compare_locations.py rosettes --move 1 2
python -I -B roi/compare_locations.py rosettes
```

The first comparison goes from region-0001 to region-0002. Of 49,152
shared pixels, copying local XY directly would put 6,144 outside the
second map. Omitting `--move` checks every direction. Across both directions,
92,160 moves land on a different in-bounds pixel. Among 7,214 equal map
bytes there, 311 hide a changed depth profile.

For an ordered point list, translate each location using the formula above.
Keep repeats, carry native Z unchanged and flag out-of-bounds entries
separately. Both queries give the same three entries in order. The third point repeats the first, so there are two distinct parent pixels. Compare `head2d_u8`, `head3d_u8` and `z_native`.

```sh
python -I -B profiles/profiles.py rosettes/region-0001 --xy 160 160 --xy 164 170 --xy 160 160
python -I -B profiles/profiles.py rosettes/region-0002 --xy 32 128 --xy 36 138 --xy 32 128
```

For private points use separate [local point files](../profiles/README.md)
with `--points`. For your own small set, replace `rosettes` in the comparison
commands with the complete verified folder containing `index.json`. Keep
files stationary and results private. Use absolute paths without `..`.

The [local comparison](compare_locations.py) stops if any correctly
translated overlap disagrees. Repeated regions count separately. Changes
and bins cover only `displaced_in_bounds`, excluding `out_of_bounds` and
`same_address`. A null rate means an empty denominator. Zero matched
comparisons means no shared pixels. The JSON omits paths, coordinates and
individual readings.

Selected windows must fit 2,048 pixels per axis, 64 MiB of map and scored
bytes in total and 128 MiB of directed comparisons (moves times one plus
scored planes). Allow additional memory for decoding and temporary arrays.

## Two measured fields

We deliberately copied local XY unchanged across every overlap in
[two fields](CASES.md). Every copy landed in bounds at the wrong pixel.
We compared intended and displaced readings **within the same destination**.
A profile changed if any scored plane differed.

Field A is the PHerc. 1667 strip with 62 scored planes. Field B is the
whole coarse PHerc. 9B field with 16. Here A and B name fields. The
lettered boxes in the [request list](CASES.md) are separate.

Each field has 16,640 pixels in two regions and 1,536 in three,
giving 42,496 directed moves across 18,176 shared pixels.

| Directed moves | Field A | Field B |
|---|---:|---:|
| Scored planes per move | 62 | 16 |
| Depth bytes changed | 14.90% | 27.02% |
| Map changed | 37,299 | 31,380 |
| Profile changed | 42,340 | 40,998 |
| Either changed | 42,350 | 41,152 |
| Only map changed | 10 | 154 |
| Neither changed | 146 | 1,344 |
| Profile changed given equal map | 5,051 / 5,197 (97.19%) | 9,772 / 11,116 (87.91%) |

Field A had 42,350 − 37,299 = 5,051 profile-only changes
among 42,496 − 37,299 = 5,197 map matches.

## Count each scored byte

Each scored plane counts separately. The map counts once per move.
The JSON lists bins in the order below, with separate map and depth arrays.

| Absolute byte difference | A map | B map | A depth | B depth |
|---|---:|---:|---:|---:|
| 0 | 5,197 | 11,116 | 2,242,249 | 496,212 |
| 1 | 14,274 | 13,658 | 153,984 | 97,816 |
| 2–4 | 16,733 | 10,053 | 144,949 | 53,378 |
| 5–15 | 6,292 | 6,189 | 93,280 | 26,467 |
| 16–63 | 0 | 1,451 | 290 | 5,280 |
| 64–255 | 0 | 29 | 0 | 783 |
| Changed bytes | 37,299 | 31,380 | 392,503 | 183,724 |
| Total bytes | 42,496 | 42,496 | 2,634,752 | 679,936 |

With correct translation, the map byte and scored profile agreed in all
21,248 unordered comparisons per field. A stored zero and a zero supplied
by an absent tile count equally. A lost tile can mimic fill. [Check copied files](../COPY.md) first. Unscored
planes are excluded.

## Check the arithmetic

Run from the checkout root with Python 3.12.

```sh
python -I -S -B roi/locations.py
```

[The standard-library script](locations.py) rebuilds the geometry and checks
both tables on this page. It cannot regenerate field scores. These repeated
comparisons measure the effect of deliberate coordinate reuse. No operators
were tested. The results establish no user error rate, speed advantage or
evidence of ink.
