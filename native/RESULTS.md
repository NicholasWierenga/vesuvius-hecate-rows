# One export at native resolution

**Hecate Rows produced both original output formats for a complete 21,231 × 14,682 field in one local run.** The completed export used the earlier numerical worker under separate supervision. The [new Windows launcher](#what-the-public-commands-reproduce) passed preflight. Its field attempt stopped after a monitoring failure.

The completed run kept the running blend in RAM, with no temporary blend files. The largest observed working set for the worker was 3.704 GiB. This shows one way to produce both outputs with bounded intermediate buffers. It gives neither the minimum RAM required nor a test of ink recognition.

[Plan or reproduce the run](README.md) · [Check the source](SOURCE.md) · [Compare three regions](CORES.md) · [Plan smaller reference jobs](SPLIT.md) · [Inspect the pair](../profiles/DESK.md)

![One native export took 64 minutes 17 seconds including checks. The worker peaked at 3.704 GiB. The map and volume represent 31.934 GiB logically and occupy 0.900 GiB by encoded file length. An interrupted attempt adds 5 minutes 40 seconds.](../figures/native-cost.svg)

The complete run took **64 min 17 s**. The map and volume represent 31.934 GiB of logical samples and occupy 0.900 GiB by stored file length, including metadata. [Open the full-size figure](../figures/native-cost.svg).

**Planning another run?** After staging the source, software, model and any retained results, leave headroom above **62 GiB free on the output drive**. The Windows launcher budgets 22 GiB for a run and keeps 40 GiB free. It also checks for 32 GiB of available system memory and 12 GiB of free GPU memory before starting a worker. The measured file size and worker peak describe one completed job.

To reproduce the main timing, storage and coverage calculations from the [published table](native-comparison.csv) without an input, model or GPU, run `python -I -S -B native/read_counts.py` from the repository root. The [arithmetic](read_counts.py) checks how selected Rows, carry and three-region totals fit together. It does not rerun or validate predictions.

## Input and execution

This is the **same PHerc. 9B T2 tracing** as the [earlier coarse test](../extension/README.md), now using the complete level-0 array at 2.401 µm in forward order. These two resolutions are related observations. The run used the [Hecate 2.4 µm checkpoint and paired feature helper](../USAGE.md#install-the-providers-and-weights), BF16 on one RTX 5080 Laptop GPU, 256 × 256 patches at stride 128 and batches of two. The worker processed 18,496 of 18,810 nominal windows in 9,289 model calls.

The input reader requested 19,090 distinct chunks once each. The 18,092 stored bodies returned 32,309,706,752 bytes from full source chunks. The 998 verified omissions include every partial boundary chunk. This counts the logical payload at the local store boundary. It excludes preflight and validation reads. Operating-system caching, physical disk traffic and download costs are separate.

The 8-bit PNG contains 311,713,542 model scores. The volume covers 33,976,776,078 positions. Only planes 23 through 84 are evaluated. The remaining 47 planes must read as zero. The 213,052 stored volume tiles used 944,459,745 encoded bytes. A complete pair may legitimately omit an all-zero tile. A [bad copy](../COPY.md) can look the same.

The monitored process took 46 min 9 s through exit. Output readback and accounting added 17 min 21 s. The full interval from local preflight to the closing observation was 64 min 17 s. On an earlier attempt a power change triggered a stop after 5 min 40 s. We kept the incomplete run separate and started a fresh run with power changes logged. The completed attempt spent about 3.75 s off mains. Those two earlier attempts together took 69 min 57 s, excluding acquisition, recovery gaps and the [later launcher trial](#what-the-public-commands-reproduce). This single deployment does not support a general speed comparison.

## Check against the released Hecate program

**Both outputs matched across three preselected, full-width regions.** This covers 1,370 of 14,682 rows, or **9.33%** of this field. Each region had nonzero values in the map and in each of the 62 evaluated volume planes. The comparison includes all zero values too.

![The first 512, central 256 and final 602 rows were compared. Additional context rows appear in gold.](../figures/strip-coverage.svg)

An extra 1,024 rows provided context. The other 90.67% of the field has no comparison against the released CLI here.

The [official two-pass workflow](CORES.md) used three inputs with extra rows of context. The planned grid preserves the shifted last patch and its batch partner. We checked the schedule geometrically. The reference jobs did not record a per-batch trace. We compared only the predetermined interiors, in the original field coordinates. The rows below use zero-based coordinates with exclusive upper bounds.

| Region | Input rows | Compared rows | Map pixels | Volume positions, all 109 planes | Changed values |
| --- | --- | --- | ---: | ---: | ---: |
| First | 0–768 | 0–512 | 10,870,272 | 1,184,859,648 | 0 |
| Center | 6,912–7,680 | 7,168–7,424 | 5,435,136 | 592,429,824 | 0 |
| Last | 13,824–14,682 | 14,080–14,682 | 12,781,062 | 1,393,135,758 | 0 |
| **Total** | | **1,370 rows** | **29,086,470** | **3,170,425,230** | **0** |

Of the volume positions, 1,803,361,140 were in the evaluated interval. All 1,367,064,090 others were zero on both sides. The maximum absolute difference in the two 8-bit outputs was zero. Of 54,282 aligned tile positions, 16,153 had identical compressed bytes by digest and 38,129 were absent on both sides. No padding discrepancy appeared. PNG dimensions and shape-dependent metadata differ between the complete field and the smaller inputs, so the PNG comparison concerns decoded pixels.

### How much of the nonzero output did the comparison cover?

The three regions contain a smaller share of nonzero scores than their share of the field. The extra input rows used for context are excluded.

| Output | Nonzero in compared rows | Nonzero in full Rows export | Share checked against the official CLI |
| --- | ---: | ---: | ---: |
| Map | 4,642,136 | 77,666,555 | 5.98% |
| Volume | 107,748,204 | 1,799,590,737 | 5.99% |

These counts describe the stored score values after rounding. A nonzero score does not confirm ink. The regions were fixed in advance and do not constitute a random sample.

### What the reference cost

Preparing the three inputs used 26.70 s of monitored process time. Their workers took 352.98, 376.92 and 468.33 s respectively, about 19 min 58 s in total. The three local job intervals, including preflight and layout checks, took 20 min 42 s combined. The first two recorded 5.95 and 2.45 s off mains. A separate comparison took 90.23 s including its watchdog. These intervals exclude operator gaps.

Across those three jobs the local reader made 21,846 chunk requests, including repeated keys and misses. It returned 32,813,318,144 body bytes. Two passes and repeated reads of overlapping chunks contribute to that count. A simple cache can reduce repeat reads. The reference and the complete run cover different areas and use different validation steps. Their timings and byte counts do not measure a like-for-like speed or transfer gain.

[Download the native comparison counts and timing scopes](native-comparison.csv). The last region is called `M_last` in the table. Rows with a parent in `included_in` overlap the parent. The depth and region breakdowns partition the same data in two different ways. Times are rounded for display.

## A simpler way to keep the same blend

[Simple carry](../design/carry.md) uses the same model, patch grid and output writer as Rows. It keeps overlapping stripes, while Rows recycles each finished row. Both completed the field without temporary blend files.

![In the field test, peak process memory for Rows was 3.704 GiB, versus 4.657 GiB for simple carry. The observed 20.47% difference is relative to this implementation of carry.](../figures/worker-peak.svg)

| One full native export | Rows (S) | Simple carry (C) |
| --- | ---: | ---: |
| Planned host arrays | 2.362 GiB | 2.700 GiB |
| Highest worker working set | 3.704 GiB | 4.657 GiB |
| Peak sampled process tree | 3.709 GiB | 4.662 GiB |
| GPU memory reserved by PyTorch | 4,806 MiB | 4,806 MiB |
| Worker through exit | 46 min 9 s | 45 min 49 s |
| Readback and accounting | 17 min 21 s | 20 min 1 s |
| Preflight through final observation | 64 min 17 s | 66 min 32 s |

Rows used **976 MiB less peak worker memory**, a 20.47% reduction relative to this implementation of carry. Differences use the unrounded measurements. The five planned arrays explain a 346 MiB difference in the plan. A separate issue in this implementation matters here. When the code moves its live rows, the source and destination slices share a backing array. Even though the elements are disjoint, the large spans between planes can cause NumPy to make a temporary copy. One 64 × 128 × 21,231 float32 tail occupies another 663.47 MiB. In a [separate generated test](../design/CARRY2.md#a-native-width-copy-on-generated-data), moving one plane at a time lowered the process peak by a median 663.46 MiB. The complete field runs did not test this change. Tree samples can miss short peaks, and processes can share pages. The GPU figure covers the framework reservation.

The carry worker finished 20 s sooner, but its readback took 161 s longer. The final line includes both phases. The carry run recorded four intervals off mains totaling 12.25 s. Both workers ran once to completion in a fixed order with other work in between. File caches, power and machine load were uncontrolled. The earlier interrupted Rows attempt is separate from this table.

### Full-field output check

**Every decoded value agreed.** The comparison covered 311,713,542 map pixels and all 33,976,776,078 volume positions. Of those, 19,326,239,604 were in the evaluated depth range. Both heads were nonempty, and every evaluated plane contained a nonzero result. The maximum absolute byte difference was zero. Both exports had zeros throughout the 47 unscored planes and in the edge padding.

| What was compared | Result |
| --- | --- |
| PNG and three metadata files | Matching digests |
| 213,052 tile positions stored on both sides | All compressed file digests matched |
| 311,674 tile positions absent on both sides | Same zero fill over 20,020,684,686 valid positions |
| Tile stored on only one side | None |

The two exports stored 1,490 matching tiles in the clipped right column and none in the clipped bottom row. The [summary arithmetic](read_counts.py) accounts for their smaller valid areas. These aggregate counts cannot certify the contents of any individual tile.

The full comparison took a separate **23 min 8 s** including supervision. It included zeros in the counts and distinguished missing tiles from stored tiles. Totals for active windows, model calls and source requests agreed. A per-batch execution trace was unavailable. This comparison tests the two ways of accumulating and writing the results. A shared error in prediction could survive it. Agreement with the independent released CLI remains limited to the three regions above. [Compare two accepted exports](COMPARE.md#compare-the-two-completed-native-exports).

## What the public commands reproduce

The measured run used the [earlier numerical worker](https://github.com/NicholasWierenga/vesuvius-hecate-rows/tree/2e5268b2757f10067f9ac4f17a6a0ab79585e1b7) under separate local supervision. This release retains the numerical worker and adds separate Windows supervision and verification tools. **The Windows launcher has not completed a full field trial.** In a later attempt with the same input, `--run S` started the worker. A separate supervisor stopped the run when a required monitoring check failed. The cause remains unresolved. Its 7 min 29 s attempt includes setup and shutdown. The export was incomplete and was excluded from all comparisons. The [native workflow](README.md) fixes the pitch at 2.401 µm. The older fine-band benchmark is configured for a different pitch.

Three separately timed CPU checks exercised the verification code on the same local data. File caches were uncontrolled. These checks were outside the run shown in the figure.

| Check | What the check established | Elapsed |
| --- | --- | ---: |
| Source verifier | The physical header and all stored bodies matched an independently prepared address inventory. | 52.46 s |
| Completed pair checker | The selected source planes reproduced the activity and batch counts. The PNG, volume tiles, metadata, support, padding and stored byte counts passed the consistency checks. | 20 min 54.55 s |
| Windows launcher `--check` | The launcher accepted the original level-zero input, program files, separately installed providers and checkpoint with the GPU hidden. No prediction or output directory was created. | 52.92 s |

The Windows check used one local Python 3.12 environment assembled offline from verified existing installations. The 52.92 s covers the application under its guard. Rechecking the installed files, placing and checking assets in a private copy, running the command and confirming shutdown took 64.99 s together. The command finds Torch without loading it or initializing the GPU. This shows that preflight worked in a provisioned environment. The [proposed wheel installation](../wheels/README.md) has not been run.

The second check requests 64 input planes per stored chunk, or 18,970,836,992 bytes for this inventory. It opened the PNG twice and all 213,052 stored volume tiles. This checks the consistency of a completed result. [A generated control](COMPARE.md) moved a nonzero score from Z 84 to Z 83 at the same supported pixel. The checker accepted both versions with identical counters. To test depth placement, compare values at matching coordinates against a trusted reference.

Follow the [data credits and usage conditions](../extension/README.md#scope-and-credits) and the original [model and paired-proposal credits](../USAGE.md#install-the-providers-and-weights). The measurements and software were prepared with AI assistance. No scan, prediction array, image of real writing, label, model weight or third-party implementation is included.
