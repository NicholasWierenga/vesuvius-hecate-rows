# Intermediate verification, separate from large runs

The case IDs below identify measured controls. No label, transcription, CT or prediction image is included. All metrics are checks of execution and storage behavior.

A model-free gather oracle and an independent dense reference each passed eight generated cases. These cover final origins one pixel apart, non-default strides, odd depth with reversal, blank patches in partially active nominal batches, fine depth margins, and a rounding tie that changes if the sums are reordered. The synthetic I/O suite counted 315 selected chunks and 1,046 depth-plane chunk handoffs. Every one occurred once in its case. A separate four-test suite checks sparse Blosc decoding, edge padding, guard failures and resource estimates. The five-test independent comparator checks edited chunk and metadata refusals.

## Small GPU checks

On one local RTX 5080 Laptop GPU, all three programs returned exactly equivalent paired files in these seven complete cases. M is the official two-pass release. P is the proposed one-pass implementation. S is the new row-streaming adapter. In each comparison both the decoded checks and every compared final file digest agreed.

| Input | Direction | Format | M input requests | P input requests | S input requests |
|---|---|---|---:|---:|---:|
| Generated 19 × 65 × 129 | forward | BF16 | 20 | 10 | 2 |
| Same generated case | reverse | BF16 | 20 | 10 | 2 |
| Generated 67 × 257 × 513 | forward | BF16 | 90 | 45 | 15 |
| Same generated case | reverse | BF16 | 90 | 45 | 15 |
| Generated 17 × 61 × 57, blank | reverse | FP32 | 2 | 1 | 1 |
| PHerc0139 109 × 512 × 512 | reverse | BF16 | 72 | 36 | 16 |
| PHerc0139 21 × 512 × 512 | forward | BF16 | 648 | 324 | 16 |

Counts are Zarr chunk requests, including checks of absent zero-filled chunks. The real center samples are private 512 × 512 subsets of the locked crops with opposite orientation to the large jobs. Both are derived from **one** public surface. They contain 34,078,720 decoded 3D values and 524,288 PNG pixels in total, counting each site once. The two original output heads are distinct. We did not compare a depth projection of the 3D output with the 2D output.

The first multi-case warm check stopped before launching its second model because Torch's interop thread setter is single-use per process. The corrected validation harness sets that option once, then reuses interpreter imports. It retained the aborted record and repeated the same generated case without changing predictions or settings. No functional check time is presented as a speed trial.

## Closest simple alternative

The separate CPU carry control keeps 256 float rows plus the exact overlap required at a boundary. It uses the same source order, source cache and quantization. It also avoids temporary blend files. Seven generated comparisons produced identical decoded pairs and the same compressed byte totals. This is a constructed synthetic control. It has no measured model, full-file or end-to-end time claim.

| Planned live buffers in MiB | S float + byte band | Carry float + PNG band | Carry quantized tile |
|---|---:|---:|---:|
| Fine, width 4,096 | 256 + 63 | 384 + 1 | 3.875 |
| Coarse, width 3,072 | 13.5 + 12.75 | 60.75 + 0.75 | 1 |

The difference against a simple band is much smaller than against full-image accumulation. The table excludes common input buffers, network activations, temporary arithmetic and the runtime. These sizes alone do not demonstrate a change in the minimum PC requirements. The most direct operator benefit to test is eliminating the paired provider’s large working files with an independently runnable adapter, preserving global scheduling and producing both standard file products.
