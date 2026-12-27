# How much memory does the blend need?

**Two changes helped on generated CPU workloads.** Copying the overlap one plane at a time lowered peak committed memory by a median 645.47 MiB in one experiment. In a different experiment, retiring completed sections sooner lowered peak worker working set by about 30.4% versus Rows. A specialized alternative used slightly less memory again.

Both experiments used Windows x64, CPython 3.12.16, NumPy 2.5.5 and one numerical thread in a fresh process for each observation. They generated 21,231-column inputs and artificial float32 patch scores, with 256 × 256 patches at stride 128 and batches of two. **No model, scan or GPU was involved.** For actual exports see the [native field report](../native/RESULTS.md).

Compare methods within one experiment. The bands differ in height, blank windows, weighting, callback lifetimes and how outputs were checked. Even the shared Rows method cannot turn these into a measured Frontier versus plane-wise carry comparison.

## Moving an overlap on an 858-row band

[Carry (C)](carry.md) copies all the planes at once. Direct-loop C2 replaces that assignment with one copy per plane. Each version moved 128 rows three times. The first two moves carried 128 rows of partial sums each. The last carried 90 finished rows awaiting output plus 38 unused rows. [Rows (S)](../stream_core.py) reuses its accumulation rows in place.

Each table entry is **peak Windows Job commitment in MiB**. The Job counter includes process startup, checksums and PNG readback. Commitment is memory the operating system has promised to back. It does not identify which pages were resident or which allocation set the peak.

| Run order | Rows | Carry | Direct-loop C2 | Carry minus C2 |
| --- | ---: | ---: | ---: | ---: |
| S, C, C2 | 2,205.223 | 3,203.773 | 2,558.680 | 645.094 |
| C, C2, S | 2,205.207 | 3,203.887 | 2,558.184 | 645.703 |
| C2, S, C | 2,205.492 | 3,204.242 | 2,558.773 | 645.469 |

All nine runs agreed on the selected inputs, ordered groups, map, depth slabs and generated PNG. They processed 878 active patches in 467 calls, producing 18,216,198 map bytes and 1,129,404,276 evaluated depth bytes per run.

- Direct-loop C2 used 645.09–645.70 MiB less than C. The median within-round reduction was **20.14% of C**.
- Rows used 352.98–353.46 MiB less than direct-loop C2. The median reduction was **13.81% of C2**.
- The shortest elapsed time for the blend and its generated inputs occurred in the second slot of each round, a different method each time. That clock excluded process startup and PNG readback.

[Try a smaller check](CARRY_STREAM.md) on 751 columns with NumPy and Pillow. It uses the same direct loop. The [separate copy experiment](CARRY2.md#a-native-width-copy-on-generated-data) measures just one transfer and clear, with the array already allocated. Its 663.46 MiB result refers to working set.

## Retiring completed sections on a 1,370-row band

[Frontier (F)](FRONTIER.md) separates completed and still-changing values within each horizontal section. The primary comparison used Rows then Frontier and the reverse order. The **worker working set** is the process’s resident-memory high-water mark. The **Job commitment** column measures committed memory. Each includes setup and verification. Results below are in MiB, in execution order.

| Pair | Method | Worker working set | Job commitment |
| --- | --- | ---: | ---: |
| Primary 1 | Rows | 2,179.652 | 2,172.961 |
| Primary 1 | Frontier | 1,516.461 | 1,508.445 |
| Primary 2 | Frontier | 1,516.465 | 1,508.457 |
| Primary 2 | Rows | 2,179.645 | 2,172.902 |
| Fixed banks | Separate banks | 1,561.559 | 1,553.707 |
| Fixed banks | Frontier | 1,515.684 | 1,507.629 |
| Deferred rounding | Deferred rounding | 1,511.324 | 1,503.352 |
| Deferred rounding | Frontier | 1,515.875 | 1,507.742 |

The primary comparison required Frontier to use at least 10% less of each measure in **both** pairs, with no overlap between the observed ranges. It passed. Working set fell by 30.43% in each pair. Job commitment fell by 30.58% in each pair. All percentages use the original byte counts. For the first pair the named arrays shrank from 1,733,808,384 to 1,038,588,532 bytes (40.10%). The process peak includes other memory, so its percentage change is smaller.

### Two simpler alternatives

- **Separate banks (K)** used distinct fixed float and byte buffers. Frontier used 45.88 MiB less working set and 46.08 MiB less commitment in one pair.
- **Deferred rounding (D)** kept 38 completed rows as sums until tile assembly and reused spare space to stage map values. This shape-specific design used **4.55 MiB less working set and 4.39 MiB less commitment than Frontier** in its single pair. The comparison was specified after small-scale tests and before the full-width trials. The result rules out claiming Frontier is necessary for this memory budget.

These two pairs are reported separately from the primary comparison. K and D were implemented controls. The [capacity table](FRONTIER.md) describes theoretical layouts with different staging. Its Fixed column is not the observed K implementation. D here means deferred rounding. Earlier [worker comparisons](../extension/REPLAY.md) use D for dense accumulation.

The eight workers used identical inputs and evaluator call order, with 1,645 active patches in 824 calls. The map and depth streams matched separately in their own delivery order, including 29,086,470 map bytes, 1,803,361,140 evaluated volume bytes and 30,876 padded plane tiles. The check covered the values a writer would receive. It did not create an encoded PNG or Zarr store. Row and tile events can interleave differently between methods.

## What can be reproduced here?

The public checks exercise the arithmetic and output contracts on small generated inputs. They do not include the private Windows measurement harnesses or reproduce the full-width peaks. The results do not establish minimum RAM, speed, score quality, operator time or memory for a complete model run.

The software and analysis were prepared with AI assistance. See the [license](../LICENSE) and [related work](../prior.md).
