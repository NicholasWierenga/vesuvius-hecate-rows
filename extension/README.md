# Five ways to produce the same Hecate outputs

**The [official two-pass CLI](STOCK.md) and Hecate Rows produced identical files** on a complete 9.604 µm field of PHerc. 9B and a full-width 2.399 µm band of PHerc. 1667. Rows avoided the 1.23 and 3.92 GiB of temporary blending files used by the release. Its single-process peak working set was 41.3% and 45.1% lower respectively.

The [overlap control](#additional-overlap-control) is the harder comparison. It also needed no temporary blend files and produced identical files. Rows used 3.55% less peak process memory on 9B and 18.18% less on the wide band. The overlap method finished sooner in both one-off runs. None of the tested programs ran out of memory.

![Memory in MiB for the same output pair. The 1667 band used 3247 MiB of host memory with Rows, 3969 with overlap and 5915 with the original CLI.](../figures/additional-fields.png)

The figure uses single-process peaks across all five methods. These results span the original field comparison, two later overlap checks, and a final two-pass comparison. Measurements are machine-specific. The controls share these inputs and are not independent samples of the population of surfaces.

[Original six jobs](resources.csv) · [Four later controls](controls.csv) · [Reproduce the original six](REPLAY.md) · [Overlap instructions](../carry_case/REPLAY.md) · [Official two-pass instructions](STOCK.md)

## First six field jobs

**Both outputs matched in all four direct comparisons.** The two fields contain 35,692,516 PNG pixels and 2,175,745,460 Zarr positions, counting each site once. Each comparison included implicit fill and edge tiles. The decoded values, three metadata documents and file digests all agreed, including digests of the compressed chunks. Both outputs were nonempty. All planes outside the evaluated depth interval were zero.

The streamed and dense methods both avoided temporary blend files. On the fine band, streaming used one quarter of the dense float buffer. Peak sampled memory for the worker and its child processes was 3,251.8 MiB with streaming and 6,205.7 MiB with dense accumulation. The dense method finished sooner on both fields in these single runs.

[Run the comparison](REPLAY.md) · [Measurements in bytes and seconds](resources.csv) · [Original square crops](../RESULTS.md) · [Local viewer](../profiles/DESK.md)

## What was compared

* **P** runs [darthceltic85’s paired Hecate proposal](https://huggingface.co/scrollprize/hecate/blob/24a28567c71ef9dd954a3367779c5f8a3481ad78/hecate.py) at 24a28567. It maps full-field float sums, weights and a byte image to temporary files.
* **S** runs Hecate Rows with the [release provider](https://huggingface.co/scrollprize/hecate/blob/9cb86e500e944b11a06a7020403cde5dffb5bcb2/hecate.py) at 9cb86e50 and the proposal’s shared feature helper. It reuses rows as soon as later windows can no longer reach them.
* **D** uses the same reader, batch order, helper and output writer as S. It keeps the full float blend in host RAM. This comparison isolates the effect of retiring rows more closely than P versus S.

All three use the same checkpoint per field and BF16. The measured computation, worker and comparison logic agree with Hecate Rows [revision b6639d64](https://github.com/NicholasWierenga/vesuvius-hecate-rows/tree/b6639d649f237c827e1f223cc653dc9b01977184). The public package normalized line endings and changed the launcher’s interpreter variable. The replay script here is a separate interface to that package. The official two-pass program was measured separately after these six runs and the two overlap checks.

**PHerc0009B T2, segment 20250510172804.** The full level-2 XY field contains 21 × 3,671 × 5,308 values in Z,Y,X order after averaging original layers [13,97) in groups of four. Its isotropic pitch is 9.604 µm. The earlier PHerc0139 coarse crop used 9.596 µm. Both use the nominal 9.6 µm checkpoint. The new test ran in reverse with stride 32 and batch 8. It evaluated Z [3,19) in input coordinates. S and D were each compared with P.

**PHerc1667 T2, w012, segment 20251206103305.** The local level-0 band covers Y [19200,20224) across the full width, with shape 109 × 1,024 × 15,827. Its 2.399 µm pitch matches the earlier PHerc0139 fine crop. The 2.4 µm checkpoint ran forward with stride 128 and batch 2. It used Z [22,86) and evaluated Z [23,85). D and P were each compared with S. Every row of the local band was checked. These tests cannot establish agreement with a run on the full parent surface.

| Field | PNG sites | Zarr sites with fill | Sites at evaluated depths | Scheduled windows | Active windows | Model calls |
|---|---:|---:|---:|---:|---:|---:|
| 9B | 19,485,668 | 409,199,028 | 311,770,688 | 18,810 | 18,499 | 2,343 |
| 1667 | 16,206,848 | 1,766,546,432 | 1,004,824,576 | 861 | 816 | 412 |

Active windows and calls come from S and D. P did not record these two counts.

The [array preparation instructions](REPLAY.md#prepare-local-inputs) link each original source. Logical coverage includes the zero-filled margins of each output. The full-width strip tests a wide accumulator, a shifted final X origin and partial rightmost tiles. Nothing in the test measures a complete fine-resolution surface.

## Temporary storage and host buffers

| Field | P mapped files, B | S float blend, B | D float blend, B | Pending in each of S and D, B | Calculated carry buffers, B |
|---|---:|---:|---:|---:|---:|
| 9B | 1,422,453,764 | 24,459,264 | 1,402,968,096 | 23,100,416 | 112,474,112 |
| 1667 | 4,294,814,720 | 1,037,238,272 | 4,148,953,088 | 255,257,856 | 1,563,972,352 |

P’s four simultaneous file lengths agreed with Windows allocation snapshots and the mapped byte count. P used 73 bytes per XY site on 9B and 265 on 1667. S and D recorded zero writable blend mappings and zero sampled scratch bytes. All methods still need space for the final outputs.

S and D keep one float sum for each evaluated depth, one for the PNG and one weight. On the fine band P maps sums for all 64 selected planes, while S and D keep only the 62 evaluated planes. S holds 64 rows on 9B and 256 on 1667. D holds the full height. Both buffer 256 rows of output bytes.

A simpler [256-row carry design](../design/carry.md) can also avoid blend files. Its calculated sizes include 32 or 128 overlap rows, a PNG stripe and a single depth tile. These buffer counts exclude input caches, arithmetic workspace, models and codecs.

## Worker measurements

The first three columns after the run name are seconds. The four memory columns are MiB, with 1 MiB equal to 1,048,576 bytes.

| Run | Input check | Worker wall | Post-check | Single process peak | Sampled tree RSS | CUDA allocated peak | CUDA reserved peak |
|---|---:|---:|---:|---:|---:|---:|---:|
| 9B P | 0.863 | 685.266 | 0.359 | 2,903.2 | 2,905.7 | 2,380.4 | 3,986.0 |
| 9B S | 0.713 | 531.172 | 63.862 | 1,746.5 | 1,751.3 | 2,375.2 | 3,984.0 |
| 9B D | 0.697 | 521.735 | 29.730 | 3,051.5 | 3,055.4 | 2,375.2 | 3,984.0 |
| 1667 S | 1.362 | 141.843 | 0.658 | 3,247.0 | 3,251.8 | 4,232.1 | 4,806.0 |
| 1667 D | 1.035 | 129.079 | 81.220 | 6,201.5 | 6,205.7 | 4,232.1 | 4,806.0 |
| 1667 P | 1.179 | 262.219 | 60.955 | 5,958.6 | 5,961.6 | 4,299.1 | 7,318.0 |

Each worker ran in a fresh process on an RTX 5080 Laptop GPU. Wall time includes startup, model loading, processing, writing and exit. The separate post-check covers output accounting and, after the first run on each field, comparison against that first run. It excludes an earlier layout check.

Windows records the single-process working-set peak. Tree sampling can miss short peaks or count shared memory twice. Mapped storage may overlap resident pages. CUDA allocations and reservations also overlap. On the band, the gap between P and S was 2,512.0 MiB for peak reservations but only 67.0 MiB for peak allocations.

For coarse D, the benchmark worker still estimates 1,769,472 bytes for quantization. The [standalone planner](../plan_memory.py) allows 7,077,888 bytes for D and 1,769,472 bytes for S. The table reports measured working sets. The error in that estimate does not change the recorded buffer sizes, file lengths or agreement checks.

## Chunk requests

| Run | Distinct input keys | Input requests | Misses | Input bytes returned | Output read attempts |
|---|---:|---:|---:|---:|---:|
| 9B P | 1,218 | 29,394 | 180 | 10,051,485,696 | 9,408 |
| 9B S or D | 1,218 | 1,218 | 13 | 414,597,120 | 0 |
| 1667 P | 992 | 3,458 | 234 | 5,757,599,744 | 31,744 |
| 1667 S or D | 992 | 992 | 71 | 1,644,773,376 | 0 |

S and D each requested every input key once, including sparse zero-fill keys. P revisited keys as windows overlapped. P used Zarr store operations. S and D wrote finished chunks directly. The counts describe application requests. Operating-system caches and deferred writes prevent inference of physical disk traffic.

There was one sequence per field. Other work briefly overlapped the streamed 9B run. Cache state and clocks were uncontrolled. The tests establish agreement of the exported files and document memory use on this machine. They do not establish a speed ranking, equality of intermediate floats or ink accuracy.

## Additional overlap control

Could a simpler method do the same work? After seeing the first results on the 1667 band, we specified a single additional comparison on that band. We kept the existing streamed result and changed the blend routine to [carry the overlap between neighboring stripes](../design/carry.py). This control C uses the same provider, production writer, checkpoint, batch order, input and GPU as S. Its [wrapper and replay instructions](../carry_case/REPLAY.md) are included. It was separate from the six original jobs on these two fields.

**All files, metadata and decoded values matched.** C and S both avoided temporary blend files, requested all 992 input keys once and made 412 model calls. C finished 12.640 seconds sooner. S used 17.4% fewer bytes for its blend and pending arrays. Both were practical on this computer.

| PHerc. 1667 band | Rows S | Overlap C |
|---|---:|---:|
| Blend and pending buffers, bytes | 1,292,496,128 | 1,563,972,352 |
| Single-process peak, MiB | 3,247.0 | 3,968.5 |
| Sampled process-tree peak, MiB | 3,251.8 | 3,894.6 |
| CUDA allocated peak, MiB | 4,232.1 | 4,232.1 |
| CUDA reserved peak, MiB | 4,806 | 4,806 |
| Monitored worker seconds | 141.843 | 129.203 |
| Input check seconds | 1.362 | 1.286 |
| Post-check seconds | 0.658 | 50.614 |

Windows recorded a brief single-process peak that the periodic tree samples missed for C. For this comparison use the single-process high-water marks when discussing the peak. C carries 128 extra float rows alongside its 256-row stripe. It needs a smaller pending byte buffer. Only C's post-check includes a full comparison with S. S had already been saved as the reference. The duration of one run per method cannot settle throughput.

### Second overlap check on PHerc. 9B

We chose this case after the band result to test how much of the difference remained at the coarse pitch. We kept the 9B S result unchanged, then ran the same overlap implementation with 32 carried rows. C and S made the same 2,343 calls, with 1,218 input key requests each. The complete files and decoded outputs matched.

| PHerc. 9B field | Rows S | Overlap C |
|---|---:|---:|
| Blend and pending buffers, bytes | 47,559,680 | 112,474,112 |
| Single-process peak, MiB | 1,746.5 | 1,810.8 |
| Sampled process-tree peak, MiB | 1,751.3 | 1,815.6 |
| CUDA allocated peak, MiB | 2,375.2 | 2,375.2 |
| CUDA reserved peak, MiB | 3,984 | 3,984 |
| Monitored worker seconds | 531.172 | 508.000 |
| Input check seconds | 0.713 | 0.404 |
| Post-check seconds | 63.862 | 27.608 |

The 64.3 MiB peak difference is much smaller than the 721.5 MiB difference on the band. The S post-check compared against P. The C post-check compared against S. The monitored times exclude those post-checks.

## Official two-pass comparison

Finally, we ran the [unmodified release at 9cb86e50](https://huggingface.co/scrollprize/hecate/blob/9cb86e500e944b11a06a7020403cde5dffb5bcb2/hecate.py) with both output flags on each field, first the band and then the complete coarse field. M uses the original model to carry out two full traversals in one invocation. The proposed shared-pass implementation P and our shared kernel take a different route to the two outputs. We compared each M output to the preserved S files on its field.

| Run | Worker seconds | Peak process MiB | Sampled tree MiB | Peak blend files, bytes | Input requests | Returned input bytes |
|---|---:|---:|---:|---:|---:|---:|
| 1667 M | 368.953 | 5,914.6 | 5,907.5 | 4,213,780,480 | 6,916 | 11,515,199,488 |
| 1667 S | 141.843 | 3,247.0 | 3,251.8 | 0 | 992 | 1,644,773,376 |
| 9B M | 1,138.656 | 2,975.5 | 2,979.6 | 1,325,025,424 | 58,788 | 20,102,971,392 |
| 9B S | 531.172 | 1,746.5 | 1,751.3 | 0 | 1,218 | 414,597,120 |

Both checks covered every image pixel and volume position, including fill and unscored planes. The metadata and all encoded files agreed. Both heads were nonempty on both fields. One brief peak on the M band was missed by the process-tree samples. The separately sampled safety monitor reported a minimum of 44.4 GiB available host RAM on the band and 42.9 GiB on the coarse field. Other local research was running, including source preparation and CPU checks. No model-accuracy conclusion or repeatable speed ranking follows.

**Why the temporary numbers differ from a cumulative counter.** The official PNG and 3D passes use different files. The first pass mapped 145,861,632 bytes on the band and 175,371,012 on 9B. The later 3D pass determined the peak in each case. The cumulative amounts created were 4,359,642,112 and 1,500,396,436 bytes respectively. The intervals and concurrent totals were checked with Windows file observations. These totals exclude the final outputs, the source and model caches. The input counters count Zarr requests and successful payload bytes. They do not measure physical disk traffic.

## Scope and credits

The practical choice depends on the shape of the input. A shallow band can have almost as many pixels as a square field while requiring much wider row buffers. The fine band took more peak host memory with Rows than the earlier 4,096-column square. Run the [planner](../USAGE.md#estimate-resources-before-downloading-weights) using the actual width and chunk height. Every tested method finished on this machine. There is no demonstrated minimum PC specification or documented deployment that required this change.

We used two corrected surface renders made from scans from G. Angelotti, S. Parsons, S. Johnson, E. R. Dal Prà, J. Rudolph, P. Tafforeau, A. Mirone, P. Henderson, H. Schilling, F. McDonald, D. Josey, Y. Nader, C. S. Parker and W. B. Seales, [*Vesuvius Challenge – CT Scans of Herculaneum Papyri*](https://scrollprize.org/data#how-to-cite), Vesuvius Challenge. ESRF Grenoble (BM18) scanned [PHerc. 9B](https://scrollprize.org/data_browser/PHerc0009B) and [PHerc. 1667](https://scrollprize.org/data_browser/PHerc1667) from the Biblioteca Nazionale di Napoli in 2025. We thank the teams who traced and rendered these surfaces. The PHerc. 1667 tracing originated on a volume from [EduceLab-Scrolls, Parsons et al. (2023)](https://doi.org/10.48550/arXiv.2304.02084). The [open-data notice](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/LICENSE.txt) and both ESRF target volumes specify [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

The project credits [Giorgio Angelotti](https://huggingface.co/grgngl) for Hecate’s 3D export and darthceltic85 for the paired implementation. See [the earlier 2D streaming implementation and related work](../prior.md). The comparison follows [Villa’s depth pooling convention](https://github.com/ScrollPrize/villa/blob/47a9c37f6f8e99afdab47bb46ad425aa726f5dc0/ink-detection/scripts/prepare_9um_isotropic_input.py) on 9B and extracts a full-width subset on 1667. No scan, prediction, annotation or model is included. The MIT grant covers the original software and documentation only. Codex agents prepared and checked the comparison.
