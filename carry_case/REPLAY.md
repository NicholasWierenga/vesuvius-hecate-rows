# Replay the overlap controls

Each optional C job compares the overlap implementation with the saved row-streaming result S on one field. The [fine strip comparison](../extension/README.md#additional-overlap-control) came first. The whole-field comparison was specified after seeing the strip result. Neither control changes the six earlier jobs or requires another C result.

[c_worker.py](c_worker.py) binds the [carry generator](../design/carry.py) and its array plan to the S path in the [benchmark worker](../bench/worker.py). C finalizes 256-row stripes, retaining extra rows of float sums for the next stripe. It buffers one PNG stripe and one volume tile. The wrapper counts calls, checks shapes and stages a small statistics file. The provider, model, patch schedule, weighting and output writers stay in place.

## CPU checks

From the checkout root, use CPython 3.12 with assertions enabled. Each plan checks the public source pins and prints the prerequisites and worker arguments. It reads no inputs and creates no job. The six launcher tests use generated receipts and a simulated worker in temporary directories. These commands need only the standard library.

```powershell
python -I -B -S carry_case/replay_c.py
python -I -B -S carry_case/replay_c.py --field whole
python -I -B -S carry_case/test_replay_c.py
```

The two generated binding tests need NumPy. They exercise a skipped window, overlap across a stripe boundary, an 83-column terminal step, a 211-column output tile, reversed depth and padding. The seven original generated cases also need numcodecs and Pillow. Expect two passing tests and a final `PASS` from the seven cases. These checks use no trained model.

```powershell
python -I -B carry_case/test_c.py
python -I -B design/carry.py
```

## Optional local measurement

Complete the [two field comparisons](../extension/REPLAY.md) first. Keep all six successful jobs, the untouched S bundles and the independently verified local identities in `$local`. Use the same [PowerShell helper and offline providers](../USAGE.md) and [Windows benchmark environment](../REPRODUCE.md#prepare-the-gpu-comparison), including `temp/cache`, `HECATE_ROWS_PYTHON`, `HECATE_ROWS_CORES` and thread limits. Keep the interpreter, logical CPUs and GPU fixed. Use trusted stationary directories without links, a single writer and one idle GPU.

Both fields use CUDA BF16. Shapes are Z × Y × X and evaluated Z intervals use the original prepared input order with the upper endpoint excluded. The strip uses input depth [22,86).

| Field | Input | Shape | Pitch | Direction | Batch | Stride | Extra rows | Evaluated Z | Worker timeout |
|---|---|---|---:|---|---:|---:|---:|---|---:|
| `strip` (default) | `fine.zarr` | 109 × 1,024 × 15,827 | 2.399 µm | Forward | 2 | 128 | 128 | [23,85) | 360 s |
| `whole` | `coarse.zarr` | 21 × 3,671 × 5,308 | 9.604 µm | Reversed | 8 | 32 | 32 | [3,19) | 635 s |

Monitor AC power throughout. The launcher checks power at stage boundaries. Allow 12 GiB each of free disk and GPU memory. The monitor limits sampled worker-tree RSS to 11.5 GiB. The launcher checks reported CUDA reservation against 12 GiB. Track the 36 GiB working-storage budget separately. Reserve additional time for verification, at least 90 seconds for the whole field.

With the default paths, create the private output parent once. Skip this step if it already holds the other completed control.

```powershell
New-Item -ItemType Directory -Path ../carry-jobs -ErrorAction Stop | Out-Null
```

Choose **one** command. Each explicit `--run` starts at most one C worker. The selected destination must be absent. Stop on any failure or power interruption and retain partial evidence.

For the full-width PHerc. 1667 strip, use the original command. Adding `--field strip` gives the same selection.

```powershell
Invoke-HecatePython -I -B carry_case/replay_c.py --run --whole $local.whole --strip $local.strip
```

For the complete coarse PHerc. 9B field, use the following command. A prior strip-C job is unnecessary.

```powershell
Invoke-HecatePython -I -B carry_case/replay_c.py --field whole --run --whole $local.whole --strip $local.strip
```

## Read the result

The [launcher](replay_c.py) checks earlier receipts against both local identities, validates the selected S export and rehashes the selected input. It compares `../carry-jobs/strip-C` against `../field-jobs/strip-S`, or `../carry-jobs/whole-C` against `../field-jobs/whole-S`. Inspect the C job's `compare.json`. Both outputs must be nonempty. Require matching metadata, zero changed values and zero file digest mismatches. Every value outside evaluated Z must be zero. The launcher also checks S and C activity, read and output counters. Equal counts alone cannot establish evaluation order.

Compare `stats.json` and `monitor.json` separately. Use the Windows single-process high-water marks for peak individual working set. Tree RSS and temporary storage are sampled and can miss short peaks. The monitored duration includes startup, wrapper overhead and the inner worker timer. Input checks and output comparisons are separate. The public launcher includes the export layout check in postprocessing. The measurement launchers performed a layout check before starting that timer. Whole-S originally compared against P, strip-S supplied its own field's reference, and each C compared against S. The earlier whole-S worker briefly shared a CPU core with generated checks. The runs occurred at different times with uncontrolled caches. A single pair cannot establish a speed ranking or prediction quality.

This AI-assisted replay uses the measured C wrapper with a public launcher tested through dry runs and simulated dispatch. The distributed carry source differs from the measurement build in line endings and a trailing blank line. These checks cannot authenticate historical code, receipts or input identity. Keep local identities, inputs, logs and predictions private. The [field credits and noncommercial terms](../extension/README.md#scope-and-credits) and [provider terms](../USAGE.md) apply.
