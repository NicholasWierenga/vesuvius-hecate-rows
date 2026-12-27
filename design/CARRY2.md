# C2 · Copy the carry rows one plane at a time

One small change can remove a temporary allocation when the [carry control C](carry.md) retires a stripe. On a generated 511 × 769 case the median peak tracked by Python fell from **151.88 to 123.38 MiB**. Two other generated streams had effectively unchanged peaks, including a case that carried 128 rows. Every previous C measurement and replay still uses [the original C](carry.py).

## Try it on a CPU

Use a clean, trusted Hecate Rows checkout with LF line endings, CPython 3.12 and NumPy. From the checkout root run

```sh
python -I -B design/check_carry2.py
python -I -B design/probe_carry2.py --streams
```

The commands generate inputs in memory and print JSON. No scan, network, checkpoint, GPU, provider or disk array is needed. The first command checks outputs. The second checks whether this NumPy build exhibits the temporary. It runs the stream probes only if the positive and negative allocation controls pass and the stock pattern is observed. Inspect `stock_spill_observed` in the JSON. A normal exit with `false` is inconclusive for the peak claim.

For a separate experiment, import `carry_rows` from `design.carry2` with the checkout root on the Python path. Its six arguments are the existing plan, volume, weighting window, evaluator, synchronous 3D sink and stats dictionary. Consume the slab within the sink callback, and exhaust the iterator to finalize the counters. C2 has no launcher mode. Keep any C2 results separately labeled.

Use the same fixed, normalized float32 weights as the original application. Its window is bounded between 0.001 and 1. A custom array of positive, finite weights can still overflow during accumulation if its values are extreme. Underflow can also erase a weighted prediction. The low-level routines do not screen for every such case.

## Exactly what changes

[carry2.py](carry2.py) verifies the source revisions and extracts three definitions from the pinned [carry.py](carry.py) into an isolated namespace. It compiles those definitions in memory with one assignment replaced by a call to `move_tail`. The original module and worker remain unchanged. Use trusted imports. The checks detect version drift, and Python imports [stream_core](../stream_core.py) before the module verifies its source hash.

```python
# C, inside the nonzero-spill branch
sums[:, :extra] = sums[:, T:T+extra]

# C2, after checking layout
for plane in sums:
    plane[:extra] = plane[T:T+extra]
```

Both versions then clear `sums[:, extra:]`, including when the spill is zero. The live accumulator, PNG buffer, tile sizes, model inputs, patch order and quantizer are unchanged. C2 performs one Python iteration per plane for each nonzero move.

## Why the copies are equivalent

Assume a valid integer [Plan](../stream_core.py) with positive height H, width W and batch size, patch side P equal to 64 or 256, step s from 1 through P, the supplied row-major grouping, and the documented synchronous callbacks. Stripe height T is 256. If H ≤ T there is no move.

For each internal boundary b, the shifted final Y origin is t = max(0,H − P). The last origin u strictly before b is t when t < b. Otherwise it is s × floor((b − 1)/s). This includes the case t = b in the second branch. In both branches 1 ≤ b − u ≤ P. The spill u + P − b is therefore between 0 and min(P − 1,H − b). Its maximum R obeys R < T and T + R ≤ H.

The C-order float32 accumulator thus holds T + R complete rows per plane when a move is possible. Relative to the start of each plane, the destination interval in elements is [0,RW) and the source is [TW,(T+R)W). They are contiguous, disjoint, and both lie wholly inside that plane. The next plane starts at (T+R)W. No assignment can overwrite another plane's source, in either iteration order. This also covers width one and partial output tiles.

The first buffer starts at zero. Before retirement, contributions beyond the boundary occupy at most R rows. A boundary with smaller spill has zeros in the unused suffix because the prior reset cleared all other rows and no earlier patch reaches further. Copying the entire R and applying the same reset preserves every word for the next stripe. This inductive argument holds across partial final stripes and batch boundaries. Reversing depth, trimming margins and skipping blank windows change neither the copy offsets nor the order of floating-point additions. The guarantee assumes the original layout and evaluation contract.

## A native-width copy on generated data

**Changing just the copy lowered the median paired peak working set by 663.46 MiB in this test.** The test covered one transfer and clear. The [complete field comparison](../native/RESULTS.md#a-simpler-way-to-keep-the-same-blend) used the earlier code. Subtracting this number from a field peak would assume that the same operation set the high-water mark in both experiments.

The native shape uses 64 planes and a maximum spill of 128 rows. We tested the two assignments above on a prefilled C-contiguous float32 array of shape `(64, 384, 21231)` and cleared the trailing rows after the move. Its full size is 2,087,092,224 bytes. One spill is 695,697,408 bytes. The source and destination have no common elements. NumPy 2.5.5 [checks their enclosing byte ranges](https://github.com/numpy/numpy/blob/v2.5.5/numpy/_core/src/common/array_assign.c#L142-L153). Those ranges intersect across planes, which [can trigger a temporary](https://github.com/numpy/numpy/blob/v2.5.5/numpy/_core/src/multiarray/array_assign_array.c#L341-L369). Within each plane even the ranges are disjoint.

| Peak measure | All planes at once | Per plane | Median paired decrease |
| --- | ---: | ---: | ---: |
| Windows working set | 2,687.125 MiB | 2,023.697 MiB | 663.455 MiB |
| Windows process commitment | 2,680.521 MiB | 2,015.732 MiB | 664.789 MiB |
| Traced allocation above baseline | 695,697,840 B | 412 B | 695,697,428 B |

The first two columns are medians by method. The last is the median of four within-pair differences. Windows commitment includes pages that may never reach the pagefile. Current usage after a copy can miss a temporary that has already been released.

### How to check the result

1. Use Windows x64, CPython 3.12.16, NumPy 2.5.5 and one numerical thread. Start a fresh process per observation. Allow at least 3 GiB for a process plus headroom for the rest of the system. The small [CPU checks above](#try-it-on-a-cpu) use far less.
2. Allocate a zeroed array of that shape. View its contiguous storage as consecutive uint32 words. Set word *i* to `0x20000000 + i` in blocks of 65,536. The generated words represent unique positive finite floats. Touch all pages before sampling.
3. Collect garbage, then suspend cyclic collection during the observation. Record current and peak working set and commitment to check for an earlier high-water mark. Start `tracemalloc` just before the move. Run the selected copy (one 3D assignment or the loop over all 64 planes), then `sums[:, 128:] = 0`. Sample the peaks again. Exclude verification from the measured interval.
4. Compare every result word with the pattern. For plane *p*, row *r* below 128 and column *x*, the old word index is `(p * 384 + 256 + r) * 21231 + x`. Every remaining byte must be zero.
5. Call the original assignment A and the loop B. Use order AB, BA, BA, AB. In order, the four A minus B working-set peaks were 695,603,200, 695,799,808, 695,762,944 and 695,529,472 bytes. All eight arrays passed the byte check.

Before the full-size observations, the first small practice run failed a process-count check. A Windows console process also belonged to the test job. We accounted for that process and required a drained job before proceeding. No full-size trial was repeated. The clear alone took longer in every B run, although the combined operation took less time. Neither this check nor the smaller streams below establish an end-to-end speedup.

## Generated observations

CPython 3.12.16, NumPy 2.5.5, one numerical thread. [The probe](probe_carry2.py) traces the move in isolation on preallocated distinct words. It checks all resulting words, warms each method and rotates five measured trials. The table shows median traced peak bytes above the pre-move baseline. The explicit source copy is a positive control. The last column uses `np.copyto` within each plane.

| Planes | R | W | C | C2 | Explicit copy | Per-plane copyto |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 128 | 257 | 8,421,776 | 339 | 8,421,680 | 368 |
| 64 | 128 | 514 | 16,843,152 | 339 | 16,843,056 | 368 |
| 64 | 255 | 269 | 17,560,720 | 339 | 17,560,624 | 368 |
| 18 | 32 | 256 | 590,224 | 339 | 590,128 | 368 |
| 1 | 128 | 257 | 304 | 339 | 131,888 | 368 |
| 64 | 0 | 257 | 0 | 80 | 0 | 0 |

The full 3D views are logically disjoint, but their enclosing address ranges overlap across planes. The observed multi-plane C peak tracked 4 × planes × R × W plus 400 bytes. The single-plane control lacked that large allocation. The zero-row microprobe calls the helper directly. Both carry streams skip it at zero. The observations depend on the NumPy build and allocator. Repeated moves do not imply simultaneous live temporaries.

For the complete generated producer, the probe consumes both outputs immediately and checks their digests and retained array sizes. These are forward, all-active, depth-65 tests with a synthetic batch-one evaluator and a source constant across XY. Each arm is warmed once. The table gives median traced peaks from three interleaved runs per arm. Source and window creation, model execution, codecs and file I/O are outside the measurement.

| H × W | Stride | R | C peak, B | C2 peak, B | Change |
|---|---:|---:|---:|---:|---:|
| 511 × 769 | 256 | 255 | 159,258,273 | 129,373,305 | 28.50 MiB lower |
| 512 × 769 | 256 | 0 | 96,213,505 | 96,213,513 | 8 B higher |
| 512 × 257 | 128 | 128 | 70,949,025 | 70,949,033 | 8 B higher |

A different stage can set the peak. The widest shift in these stream tests could require 50,200,320 bytes of temporary payload, yet the observed peak difference was 29,884,968 bytes. These are traced allocations on generated arrays. They do not establish a process working-set reduction, a speedup, a field-level effect or a different ranking against S.

[The independent check](check_carry2.py) compares C, C2, S and S with dense accumulation against direct full-frame float32 sums. The direct reference shares only the generated input, weights and evaluator. It constructs its own patch starts, active groups, padding, denominator, depth coordinates and quantization. Sixteen cases include clipped X/Y, shifted terminal starts, multiple retirements with unequal spills, both depth orders, odd depths, sparse and blank input, and rounding ties. Each runner matched 873,422 map bytes and 36,979,720 evaluated volume bytes over 2,056 logical plane tiles. These are emitted array comparisons, before file encoding. The suite also checked 6,400 schedules, all 256 spill lengths at the word level and 27 expected failure cases.

This optional supplement was developed with AI assistance under the [repository license](../LICENSE).
