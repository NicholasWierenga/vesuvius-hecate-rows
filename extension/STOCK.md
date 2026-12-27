# Compare released Hecate with saved Rows outputs

This optional follow-up adds two jobs to the [six field jobs](REPLAY.md). Each compares a fresh **M** bundle against the corresponding **S** bundle. M runs the [released Hecate CLI](https://huggingface.co/scrollprize/hecate/blob/9cb86e500e944b11a06a7020403cde5dffb5bcb2/hecate.py) once with both output flags. It loads one model, predicts the PNG, then traverses the field again for the full-depth Zarr. The unchanged [benchmark worker](../bench/worker.py) instruments the call. P in the earlier comparison used a separate paired proposal.

## Inspect the plan on CPU

From the checkout root with CPython 3.12, run this command first.

```powershell
python -I -B -S extension/stock.py
```

The [helper](stock.py) checks the raw bytes of [replay.py](replay.py) and its six pinned program files. It prints the prerequisites, arguments and time limits. This command needs no packages, provider, weights, data or GPU. It creates no jobs.

| Order | Reference | Z × Y × X | Pitch, µm | Direction | Input Z | Evaluated Z | Stride | Batch | Worker limit |
| --- | --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: |
| strip-M | strip-S | 109 × 1,024 × 15,827 | 2.399 | Forward | [22,86) | [23,85) | 128 | 2 | 810 s |
| whole-M | whole-S | 21 × 3,671 × 5,308 | 9.604 | Reverse | [3,19) | [3,19) | 32 | 8 | 1,650 s |

Both use BF16. Depth ranges are half-open in the prepared input's coordinates. The strip is the full local band only. The whole field uses the pooled level-2 XY extent.

## Run each case separately on Windows

1. Finish [the field replay](REPLAY.md) first. Keep its six successful job directories, both original S bundles and the independently verified local input identities in `$local`. Use one writer, stationary local copies without links and separate directories for the checkout, inputs, earlier jobs and new jobs. Keep data, digests, predictions and logs private. Follow the [field credits](README.md#scope-and-credits) and [offline provider instructions](../USAGE.md#install-the-providers-and-weights).
2. Keep the [Windows benchmark setup](../REPRODUCE.md#prepare-the-gpu-comparison), including psutil, one numerical thread, the same device and the [PowerShell helper](../USAGE.md#check-your-environment). Set `HECATE_ROWS_PYTHON` to the current interpreter's absolute path and `HECATE_ROWS_CORES` to the same one to three comma-separated logical CPU IDs as for S. The original runs used `6,8,10`.
3. Allow 24 GiB of available host RAM and 16 GiB free on the output disk. Use AC power and exclusive access to GPU 0. The system copy of `nvidia-smi.exe` must report 0 MiB used and at least 12,288 MiB free. The script repeats these checks just before dispatch.

**Supervise each run.** The public [monitor](../bench/monitor.py) stops the worker on timeout or above 11.5 GiB sampled process-tree RSS. The worker checks free VRAM and caps the Torch allocator at 67%. The helper checks power, host RAM and board memory before and after the worker and checks recorded scratch and CUDA peaks. The original experiment had additional live monitoring. Arrange independent supervision throughout. Stop on power loss, available host RAM below 19 GiB, board use over 12 GiB, scratch over 16 GiB or loss of monitoring. Samples can miss short peaks.

The examples use the defaults `--inputs ../field-inputs`, `--jobs ../field-jobs` and `--out ../stock-jobs`. Only `--run` launches a worker. Create the output parent once.

```powershell
New-Item -ItemType Directory -Path ../stock-jobs -ErrorAction Stop | Out-Null
Invoke-HecatePython -I -B extension/stock.py --run strip-M --strip $local.strip --whole $local.whole
```

Inspect `../stock-jobs/strip-M/` before continuing. Retain any failure and never reuse a destination. Stop after an incomplete job, incompatible layout or safety failure. A completed difference between otherwise valid bundles is recorded as `ok=false` and raises an error. Keep that result. The independent whole-field comparison may still proceed after review.

```powershell
Invoke-HecatePython -I -B extension/stock.py --run whole-M --strip $local.strip --whole $local.whole
```

## What the helper checks and writes

Each run checks the release provider pin, earlier job records, selected S layout, chunk count and byte total. It rehashes the selected input by address. The worker checks the checkpoint and provider before model loading. These checks assume trusted records and stable files. A matching byte total cannot authenticate S.

The launcher restricts its own CPU affinity. Each new job uses a fresh worker, private cache and scratch directories, a log, `monitor.json`, `stats.json` and a `bundle/`. The helper checks the reported device and package versions against S. It writes the [comparison](../bench/compare.py) to `compare.json`, with S first and M second. Require `job.json` with `ok=true`, two nonempty products on each side, matching metadata, zero changed PNG or volume values, zero exterior values and zero file digest differences. The comparison covers omitted zero-fill chunks and partial edge tiles.

For height H, width W and selected depth d, M maps 9HW bytes for the PNG pass and (4d + 4)HW for the volume pass. `blend_mapped_bytes` is their sum. Only the larger term is the simultaneous logical requirement. Monitor time includes launch through exit. Input verification and output checks are separate. These runs test export equivalence and resource use. They cannot establish throughput or ink accuracy.

This AI-assisted public helper passed a CPU dry run and simulated dispatch checks. No model run was repeated with it. It does not reproduce the original live watchdog or certify historical code or input identity.
