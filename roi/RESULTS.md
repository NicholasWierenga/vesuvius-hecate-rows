# Do small Hecate exports match the full field?

**All 14 regional exports matched their reference cuts byte for byte after decoding**, across both 2D maps and full-depth volumes. The seven boxes on each field used less than 5% of the full patch slots. Sharing batch IDs across rectangles tied this schedule. A simpler crop with extra context matched 9B with fewer calls but changed bytes on 1667.

**Already have a trusted pair?** [Query it directly](../profiles/README.md) with zero model calls. Otherwise, [plan the requests](README.md) first. Widely scattered boxes can touch almost every batch. Overlapping boxes each take output memory.

## Two fixed sets of requests

The 26 December 2026 experiment reused [two previously tested fields and their complete exports](../extension/README.md). We fixed both sets of rectangles from dimensions alone before comparing schedules or running queries. Every box stayed in the test.

| Prepared field | Shape Z × Y × X | Pitch | Direction | Patch side / stride / batch | Selected Z | Evaluated Z | Reference |
|---|---|---:|---|---|---|---|---|
| PHerc0009B T2, pooled level 2 | 21 × 3,671 × 5,308 | 9.604 µm | Reverse | 64 / 32 / 8 | [3,19) | [3,19) | Paired proposal P |
| PHerc1667 T2 w012, level 0 band | 109 × 1,024 × 15,827 | 2.399 µm | Forward | 256 / 128 / 2 | [22,86) | [23,85) | Rows S |

**1667 is a local band.** Its boundaries determine its patch grid. Add 19,200 to local Y to recover the surface row in `[19200,20224)`. Agreement with inference on the entire 1667 surface remains untested.

Let `W,H` be prepared width and height, `p` the patch side, and `(u,v)` the field centre rounded to the nearest 256-pixel grid intersection, ties upward. Add the size to the upper-left origin for the exclusive lower-right bound.

| Request | Origin (x, y) | Width × height |
|---|---|---|
| A, B, C for i = 0, 1, 2 | `(u-80+72*i, v-64+16*i)` | 160 × 128 |
| D | `(0, 0)` | 117 × 75 |
| E | `(W-141, H-91)` | 141 × 91 |
| F | `(floor(W/4)+7, floor(3*H/4)-95)` | 59 × 191 |
| G | `(W-p-24, v-50)` | 64 × 97 |

In [Depth Desk](../profiles/DESK.md), compare pixel `(80,64)` in A with `(8,48)` in B. Both refer to `(u,v)` and should have identical map bytes and depth profiles. Keep the region index and source record together to recover the offsets.

## What matched

An independent readback compared all 80,811 distinct XY sites per field to the saved reference and each of 19,712 repeats to its first copy. Checks covered implicit fill, increasing input Z, local dimensions, metadata and coordinate mappings. Both existing readers opened all 14 pairs.

| Decoded checks, counting overlaps | 9B | 1667 band |
|---|---:|---:|
| Map bytes | 100,523 | 100,523 |
| Volume bytes | 2,110,983 | 10,957,007 |
| Of those, outside evaluated Z and all zero | 502,615 | 4,724,581 |
| Changed bytes / metadata mismatches | 0 / 0 | 0 / 0 |
| Requests entirely zero in both outputs | 1 of 7 | 3 of 7 |

Both fields had nonzero values in both outputs. The reference lookup read one PNG per field and covered 231 logical Zarr tiles on 9B and 1,090 on the band, including fill. The test assessed export fidelity. Ink accuracy, intermediate floats and compressed file identity were outside its scope.

## How much work was selected?

The runner selects each original batch with a patch overlapping a box, including shifted edge patches and companions outside the boxes. Blank patches retain their blend weights. If all contributing patches are blank, the model skips that batch. Otherwise it evaluates all active members together, preserving accumulation order.

The table gives **nominal batches / patch slots / logical input chunk keys** calculated before blank filtering. Each job counts each `[Z,128,128]` key once, including implicit fill.

| Schedule | 9B | 1667 band |
|---|---:|---:|
| Full field or one enclosing rectangle | 2,352 / 18,810 / 1,218 | 431 / 861 / 992 |
| Seven independent original-grid jobs | 55 / 434 / 78 | 34 / 67 / 130 |
| Best independent grouping of rectangles | 41 / 322 / 57 | 22 / 43 / 86 |
| Rectangles sharing batch IDs and reads | 40 / 314 / 57 | 22 / 43 / 86 |
| Regional command | 40 / 314 / 57 | 22 / 43 / 86 |
| Separate passes for both heads, no shared cache | 80 / 628 / 114 | 44 / 86 / 172 |

Of 877 partitions, grouping A–C and leaving the others separate minimized batches, then slots and keys. Two passes could halve their key visits by sharing a cache. Combining per-box batch sets gives exactly the batches for the union. That tie rules out the planned 20% improvement over a simple exact alternative. Compared with full fields, slots fell 98.33% and 95.01%, and keys fell 95.32% and 91.33%, clearing both 90% targets.

| Observed work | 9B | 1667 band |
|---|---:|---:|
| Contributing / companion slots | 141 / 173 | 33 / 10 |
| Patches evaluated / model calls | 279 / 37 | 26 / 13 |
| Earlier full Rows model calls | 2,343 | 412 |
| Input key requests / implicit fills | 57 / 4 | 86 / 38 |
| Regional worker seconds | 29.938 | 25.125 |

One regional run per field used a fresh process with CUDA BF16 on an RTX 5080 Laptop GPU. With a 128 MiB tile cache, each selected key was requested once. Worker time includes startup, loading and export. Full inventory verification and output comparison ran separately. Physical disk traffic and relative speed remain unknown.

An earlier setup failed on a missing monitoring dependency (`psutil`) before input access or model execution. Moving that import to the host monitor left inference unchanged. No numerical trial was retried.

## Would cropping the input suffice?

We ran the paired Rows kernel on fresh grids for each tight crop and for the smallest aligned rectangle containing all its contributing original windows. Even the latter can change batch membership.

| Independent crop | Planned slots / keys | Model calls | Changed map bytes | Changed volume bytes | Affected boxes |
|---|---:|---:|---:|---:|---:|
| 9B tight | 58 / 26 | 9 | 43,209 | 214,659 | 6 of 7 |
| 9B expanded | 186 / 30 | 25 | 0 | 0 | 0 of 7 |
| 1667 band tight | 7 / 23 | 4 | 64,844 | 852,815 | 4 of 7 |
| 1667 band expanded | 51 / 94 | 21 | 5 | 47 | 3 of 7 |

Counts include overlaps. For these exact 9B requests, prefer expanded crops to reduce calls from 37 to 25. The same approach failed the zero-difference test on the band. The controls shared a loaded model per field. They tested agreement only. The cause of each difference remains unverified.

## Reuse the correct coordinates

A [follow-up check](LOCATIONS.md) compares carrying the parent address with repeating local coordinates in the next map. A matching map value can conceal a different depth profile.

## What changed after the field tests

The field tests used the regional predictor and writer before the optional launch check and the multiple-region viewer were added. The two versions use the same patch selection, tile reader and score arithmetic. The later `--expect-plan` option adds a settings check and an optional launch record. The [generated lists and plans](CASES.md) reproduce the two schedules. We have not repeated GPU inference with the final distribution.

A separate guarded CPU FP32 job used the pinned provider and checkpoint on a small invented array. Four requested pairs matched all 1,668 map and 35,028 volume bytes from the earlier full run, including overlaps. Both original batches were needed. The 43 shared files matched the earlier regional export and the new run added `launch.json`. The offline [rosette example](EXAMPLE.md) also matched between Windows and WSL2 after decoding. Two of its three PNG files differed only in compressed image data and the associated lengths and checksums. The filtered rows matched exactly. Compare decoded values before interpreting an encoding difference.

## Precedents and credit

[Villa #1247](https://github.com/ScrollPrize/villa/pull/1247) and [Oisin McGlone’s Hecate runner](https://github.com/oshcodes25/hecate-regional-inference) preserve the original grid. McGlone’s command handles one rectangle and runs each head separately. [Hecate’s paired proposal](https://huggingface.co/scrollprize/hecate/discussions/1) shares feature computation. This extension combines those ideas with ordered PNG and Zarr pairs. See the [source comparison](../prior.md). We made no timing comparison with those projects.

The [PHerc. 139 site study](https://github.com/jo-tud/vesuvius-label-j) used maps and profiles at many sites. It rendered sites separately with their own grids. This example illustrates a task, without implying numerical equivalence or adoption of this command.

See [input preparation](../extension/REPLAY.md#prepare-local-inputs) and [full source credits](../extension/README.md#scope-and-credits) for Angelotti and coauthors, Vesuvius Challenge, ESRF Grenoble BM18, the tracing and rendering teams and the EduceLab origin of the 1667 tracing. This report contains aggregate comparisons only. No scans, predictions or weights are included.
