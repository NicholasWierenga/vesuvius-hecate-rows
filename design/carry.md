# A 256-row carry control

This supplemental CPU comparison asks whether a simpler buffer can also avoid temporary blend files. Run `python -B design/carry.py` from the project root with Python 3.12, NumPy, numcodecs and Pillow. Leave Python assertions enabled. All seven inputs are generated in memory.

The [per-plane control](CARRY2.md) replaces a single NumPy assignment. It avoids a temporary allocation in the generated copy test. Historical carry workers still use the original operation.

## Why it works

Both methods share the global patch order, input reader, active batch grouping and float32 quantizer in [stream_core.py](../stream_core.py). An empty patch still adds its weight. Once the next origin reaches a 256-row boundary, no future patch can affect the completed stripe. [The control](carry.py) emits it in tiles, copies the still-live tail of sums and weights to the front, and clears the rest. Retirement occurs in origin order even within a batch. The control needs no disk-backed sums and no second visit to a patch.

For height H, patch side P, stride s and terminal origin t = max(0, H − P), consider each boundary b = 256, 512, … strictly below H. The last origin before b is t if t < b, otherwise s × floor((b − 1)/s). The maximum of that origin plus P − b over boundaries is the tail R. With no boundary, R = 0. A shifted terminal can require P − 1 rows. For example, H = 511, P = 256, s = 128 requires 255.

The separate arithmetic check agreed on **4,800 schedules**. To reproduce it, run this snippet from the project root. It enumerates each origin's extension past the end of its own stripe and checks the boundary formula.

```python
from design.carry import Plan, tail

heights = (5, 255, 256, 257, 319, 384, 385, 511, 512, 513, 575, 767, 768, 769, 999)
for d, spacing in [(16, 9.6), (64, 2.4)]:
    p = 4 * d
    for h in heights:
        for step in range(1, p + 1):
            job = Plan((d, h, 1), spacing, stride=step)
            spill = [min(h, y + p) - 256 * (y // 256 + 1) for y in job.starts(h)]
            assert tail(job) == max([0] + spill) < p
```

## Observed synthetic results

Each method gave identical decoded PNG pixels and 3D values, ordered active batches and counts. Each selected input chunk was touched once, and each logical evaluated plane tile was handed off once. The in-memory codecs omitted all-zero tiles. Compressed lengths below are observations per method and may vary with codec versions.

| Z × H × W | Direction | Step / batch | Tail | Reads | Plane tiles | Stored | Blosc bytes | PNG bytes | Active calls |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 65 × 512 × 257 | Forward | 128 / 2 | 128 | 180 | 248 | 186 | 789,528 | 3,553 | 3 |
| 67 × 511 × 269 | Reverse | 128 / 2 | 255 | 180 | 248 | 186 | 1,280,813 | 5,913 | 3 |
| 66 × 529 × 73 | Forward | 177 / 2 | 177 | 60 | 186 | 124 | 645,016 | 1,813 | 2 |
| 19 × 512 × 256 | Reverse | 32 / 5 | 32 | 54 | 32 | 32 | 1,160,905 | 18,084 | 21 |
| 16 × 575 × 267 | Forward | 32 / 7 | 63 | 63 | 96 | 96 | 1,469,261 | 22,024 | 20 |
| 21 × 513 × 97 | Reverse | 61 / 4 | 52 | 18 | 48 | 48 | 460,487 | 5,909 | 5 |
| 17 × 19 × 17, blank | Reverse | 32 / 2 | 0 | 3 | 16 | 0 | 0 | 70 | 0 |
| **Totals** | | | | **558** | **874** | **672** | **5,806,010** | **57,366** | **54** |

## Calculated large-case buffers

Each live float32 row contains E depth sums, one PNG sum and one weight over W columns. S holds P such rows plus 256 byte rows for all E+1 outputs. Carry holds 256+R float rows, 256 PNG byte rows and one reusable E × 256 × 256 byte tile. The following shapes need no clipping. Divide bytes by 2²⁰ for MiB.

| Square XY | P / s / E / R | S floats + pending MiB | Carry floats + PNG MiB | Extra carry tile MiB |
|---|---:|---:|---:|---:|
| 4,096 | 256 / 128 / 62 / 128 | 256 + 63 = 319 | 384 + 1 = 385 | 3.875 |
| 3,072 | 64 / 32 / 16 / 32 | 13.5 + 12.75 = 26.25 | 60.75 + 0.75 = 61.5 | 1 |

The verification harness materializes the small decoded arrays for comparison. The large sizes are arithmetic only. This generated check did not measure real model outputs or deployment cost. See the [later field comparisons](../extension/README.md#additional-overlap-control) for timings and process memory. Input caches, model activations, quantization workspace, codecs and runtime are outside the buffer table. Eliminating dense blend scratch is a shared property of these two algorithms.

## Worker memory on three inputs

Rows and simple carry produced matching exports without temporary blend files. The single-process working-set peak for Rows was lower in all three comparisons. **The 20.47% difference applies to the full native 9B field.** Carry finished the worker phase sooner in all three observations.

| Input | Rows peak MiB | Carry peak MiB | Rows lower by | Relative to carry |
|---|---:|---:|---:|---:|
| PHerc. 9B, pooled field | 1,746.47 | 1,810.79 | 64.32 MiB | 3.55% |
| PHerc. 1667, full-width band | 3,246.98 | 3,968.52 | 721.54 MiB | 18.18% |
| PHerc. 9B, native field | 3,792.91 | 4,768.99 | 976.08 MiB | 20.47% |

Each row compares one completed worker per method. Both 9B inputs use the same tracing. The 1667 result covers a 1,024-row band. The runs had different cache, power and machine conditions. These observations do not establish a general percentage saving or speed ranking.
