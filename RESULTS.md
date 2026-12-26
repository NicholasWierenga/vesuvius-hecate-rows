# Exact paired output on two fields of one public surface

The row-streamed runner S produced the same compressed chunk files, PNG and metadata as the earlier shared-feature CLI P. Both dense RAM D and streamed S avoided the temporary mapped files used by P. The difference between D and S is the amount of RAM needed for the blend.

| Field | 2.399 µm forward | 9.596 µm reverse |
|---|---:|---:|
| Z × Y × X | 109 × 4,096 × 4,096 | 21 × 3,072 × 3,072 |
| 2D positions | 16,777,216 | 9,437,184 |
| 3D positions including fill | 1,828,716,544 | 198,180,864 |
| Evaluated planes, half-open | [23,85) | [3,19) |
| Scheduled windows | 961 | 9,025 |
| P mapped scratch, MiB | 4,240 | 657 |
| S and D mapped scratch, MiB | 0 | 0 |
| S float sums and weights, MiB | 256 | 13.5 |
| D float sums and weights, MiB | 4,096 | 648 |
| Pending bytes in S and D, MiB | 63 | 12.75 |
| CUDA peak reserved per method, MiB | 5,812 | 3,146 |

These are two nonempty crops of PHerc0139 w029 at different pitches and fields of view. All checks compare both heads separately. At every evaluated site the decoded bytes agreed. All excluded depths were zero. The table counts each field once. It does not multiply results by trials, adapters, or comparisons. There were no differences in any direct compressed file check. This establishes equivalence for the tested files, models and environments. It does not establish equality of intermediate real-valued logits or accurate ink predictions.

## I/O observed at the application boundary

| Request or payload | Fine P | Fine S or D | Coarse P | Coarse S or D |
|---|---:|---:|---:|---:|
| Input chunk requests | 3,844 | 1,024 | 13,924 | 576 |
| Distinct source keys | 1,024 | 1,024 | 576 | 576 |
| Input bytes returned | 6,864,830,464 | 1,828,716,544 | 4,790,747,136 | 198,180,864 |
| Output chunk reads or attempts | 32,768 | 0 | 4,608 | 0 |

P also issues chunk deletions during zero-fill handling. S and D write the completed chunks directly and omit all-fill chunks. A request is an application event, not a physical disk read. The operating system can cache responses. Do not add mapped storage to the working-set measure.

## Trial ledger

Session A preceded a computer restart. Session B contains the second coarse trio only. Times include imports, model loading, file I/O, encoding and worker exit and exclude the independent comparison. Single-process peak uses the Windows working-set high-water field. Tree RSS is sampled and can miss short peaks or double-count shared pages. Both measures include framework and instrumentation costs. CUDA allocated and reserved figures overlap.

| µm | Session | Arm | Wall s | Single peak MiB | Tree peak MiB | CUDA allocated MiB | Mapped MiB |
|---|:---:|---|---:|---:|---:|---:|---:|
| 2.399 | A | P10 | 328.438 | 6,066.2 | 6,066.2 | 4,297.1 | 4,240 |
| 2.399 | A | D10 | 166.453 | 5,977.6 | 5,982.4 | 4,232.1 | 0 |
| 2.399 | A | S10 | 178.938 | 2,136.5 | 2,139.3 | 4,232.1 | 0 |
| 2.399 | A | P11 | 276.141 | 6,071.4 | 6,070.2 | 4,297.1 | 4,240 |
| 2.399 | A | D11 | 171.875 | 5,977.1 | 5,981.3 | 4,232.1 | 0 |
| 2.399 | A | S11 | 168.468 | 2,135.2 | 2,138.0 | 4,232.1 | 0 |
| 9.596 | A | P10 | 304.781 | 2,342.6 | 2,344.9 | 2,380.4 | 657 |
| 9.596 | A | D10 | 267.328 | 2,364.3 | 2,368.1 | 2,375.2 | 0 |
| 9.596 | A | S10 | 261.250 | 1,724.6 | 1,729.0 | 2,375.2 | 0 |
| 9.596 | B | P11 | 335.312 | 2,343.1 | 2,347.9 | 2,380.4 | 657 |
| 9.596 | B | D11 | 278.328 | 2,362.0 | 2,365.7 | 2,375.2 | 0 |
| 9.596 | B | S11 | 296.312 | 1,710.7 | 1,715.1 | 2,375.2 | 0 |

**No speed claim.** Two rotations ran. The third planned rotation and large serial M were omitted to leave time for independent field checks. Elapsed results are shown individually. Model startup, driver, cache, power and machine activity vary. Only instrumentation and the main memory effects are interpreted. Do not pool the two sessions. Fine S10 passed its AC launch guard but lacks a continuous power record. The published paired runner has a different input access pattern and output writer. S versus D isolates retirement more closely. D was competitive and occasionally faster.

The first fine reference P1 finished on battery power in 1,145.906 seconds. It is retained for content and storage only. Four simultaneous mapped files totaled 4,445,962,240 bytes including the 16 MiB image buffer. That also held on AC. Coarse P reserved 688,914,432 bytes including 9 MiB for its image. Independent file-stat and Windows allocation checks corroborated both sizes. The corresponding fresh S/D processes used no writable blend mappings or sampled scratch. This does not remove the need for final output disk space.

Fine S10 and D10 were checked against P1. Fine P10 was checked against S10. Coarse P10 served as the first coarse reference. Subsequent comparisons use P10 of their respective size. The S11 fine worker finished before the pause but its first post-check was interrupted. A separate saved comparison against P10 confirmed zero file digest differences, and [a second decoder](bench/recheck.py) found zero decoded differences against D11. No inference was repeated for that interruption. The record association uses the saved job names. The CSV marks P1 fine and P10 coarse as references. Each other row passed a paired comparison.

## Other ways to limit memory

An operator can split a field into overlapping full-width strips. Keep only each core's final rows and carefully preserve the global patch grid, batch boundaries, and source order. For example, a generated 3,072 × 3,072 coarse schedule with a 64-pixel window, stride 32, batch eight and every window active has 1,129 batches in one pass. Paired crops spanning rows [0,1120), [1024,2144) and [2048,3072) can keep the cores [0,1056), [1056,2080) and [2080,3072). They schedule 1,177 batches in total. Their largest mapped workspace would be about 240 MiB. Blank regions can reduce the extra work. This is a calculation of the schedule. It does not establish prediction parity or elapsed time for a crop-and-merge workflow.

## Interpretation

The operator benefit is avoiding 4,240 or 657 MiB of temporary storage while keeping the promised pair of standard outputs. The memory trade is most visible against full in-RAM D on the fine field. S uses one sixteenth of D's fine float array and one forty-eighth on coarse. The process savings are smaller because of model and library allocations. The [simple carry option](design/carry.md) can also avoid blend files. Its synthetic checks tied on output. The float sums and PNG buffer in that version would occupy 385 and 61.5 MiB. Its additional 3D tile brings the totals to 388.875 and 62.5 MiB versus S's 319 and 26.25 MiB, before common workspaces. No trained-model performance advantage over that alternative has been measured.

See the [trial CSV](measurements.csv), [smaller controls](NOTES.md), [scope and previous work](prior.md), and [reproduction guide](REPRODUCE.md). The [paired proposal](https://huggingface.co/scrollprize/hecate/discussions/1) and earlier [inksurf](https://github.com/SuperOptimizer/nwc/blob/06613a94d8f9bff7632eee5781fc007250df2205/examples/inksurf.c#L1-L23) already demonstrate shared features and 2D streaming respectively. This comparison concerns keeping both original output products. It is not a measurement of adoption or a claim to have invented streaming.

## Separate test on two more surfaces

The [complete 9B field and full-width 1667 band](extension/README.md) use a separate one-pass comparison per method. The results above cover the original PHerc. 139 experiment only.
