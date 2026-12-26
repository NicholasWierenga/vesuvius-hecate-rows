# Supplemental strip control

See the [measured post hoc control](../extension/README.md#additional-overlap-control) for the single-field result. The [generated carry study](../design/carry.md) exercises the buffering method with synthetic responses.

In a fresh process [c_worker.py](c_worker.py) binds [carry_rows](../design/carry.py) and its array plan to the S path in [the benchmark worker](../bench/worker.py). The model, patch order, weighting, PNG encoder and volume sink stay in place. The wrapper counts calls, checks shapes and stages a small statistics file.

## CPU checks

From the checkout root, run the plan with Python 3.12. It checks public source pins and prints the six prerequisites and C arguments. It reads no inputs, loads no model and creates no job. The generated binding tests need NumPy. The seven original generated cases also use numcodecs and Pillow. Keep assertions enabled.

```powershell
python -I -B -S carry_case/replay_c.py
python -I -B carry_case/test_c.py
python -I -B design/carry.py
```

Expect two passing binding tests and a final `PASS` from the seven cases. The first binding test includes a skipped window, overlap across a stripe boundary, an 83-column terminal step and a 211-column output tile. The second checks reverse depth order and padding on both axes. Neither check runs trained inference.

## Optional local measurement

First finish [the two additional field comparisons](../extension/REPLAY.md) with the [same offline providers](../USAGE.md) and [Windows benchmark setup](../REPRODUCE.md#prepare-the-gpu-comparison). Retain the six successful jobs, the untouched `strip-S/bundle` reference and the independently verified local identities in `$local`. Use stationary, trusted local directories without links and one writer. Keep the interpreter, device, logical CPUs and thread settings fixed. Use AC power and monitor it throughout. Allow 12 GiB free disk and 12 GiB free GPU memory. Stop on any failed check.

Use the PowerShell helper from [USAGE.md](../USAGE.md). These commands assume the previous default paths and a fresh output parent. Only the explicit `--run` command launches a worker.

```powershell
New-Item -ItemType Directory -Path ../carry-jobs -ErrorAction Stop | Out-Null
Invoke-HecatePython -I -B carry_case/replay_c.py --run --whole $local.whole --strip $local.strip
```

The [replay launcher](replay_c.py) checks prior receipts, validates the S export layout and rehashes the normalized fine strip. It runs C once on the entire 109 × 1,024 × 15,827 local strip at 2.399 µm, forward, stride 128, batch two, BF16. The input depth is [22,86) and evaluated depth is [23,85). The monitor allows 360 seconds and 11.5 GiB sampled worker-tree RSS. The launcher checks the reported CUDA reservation against 12 GiB. Keep any failed directory and stop.

Inspect `../carry-jobs/strip-C/compare.json`. Both decoded outputs must be nonempty, all metadata must match, values outside the evaluated depth must be zero, and changed values and file digest mismatches must be zero. Compare `stats.json` and `monitor.json` with strip-S separately. The monitored duration includes wrapper overhead and excludes input verification and output comparison. The inner worker timer is nested within that duration.

This AI-assisted replay uses the measured C wrapper and a new launcher for the public benchmark. The distributed carry source differs in file digest from the measurement build. A source comparison found only a trailing blank line and line endings. The wrapper passed generated checks with the distributed code. The launcher has been tested as a dry run and with a simulated worker. These checks cannot certify historical code or data identity. Keep inputs, local identities, predictions and logs private. The [field credits and noncommercial terms](../extension/REPLAY.md) and [provider terms](../USAGE.md) apply.
