# Reproduce the paired-output comparison on Windows

This checks whether the same Hecate checkpoints produce matching 2D PNGs and full-depth 3D Zarr volumes with different temporary storage. It evaluates numerics, storage and resource use. The two surface fields come from one scan. They cannot establish model accuracy or generalization.

## Generated checks

Start PowerShell at the root of a new private checkout. Complete [the environment check](USAGE.md#check-your-environment), including the `Invoke-HecatePython` function, in the same shell. For these tests you need CPython 3.12, NumPy, Zarr-Python 3, numcodecs and Pillow. Keep assertions enabled. These commands use invented arrays and require no downloads, Torch, CUDA, provider code or checkpoints.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
Invoke-HecatePython -B math/gates.py
Invoke-HecatePython -B design/check_io.py
Invoke-HecatePython -B design/carry.py
Invoke-HecatePython -B testreview/extra.py
Invoke-HecatePython -B -m unittest -v test_plan
Invoke-HecatePython -B -m unittest discover -s bench -p 'test_*.py'
```

Expect eight arithmetic passes, eight I/O cases, a final `PASS` for seven overlap-carry comparisons, three more stripe cases across three runners, six planner tests and nine benchmark unit tests. The arithmetic check independently gathers expected pixels. The I/O check counts chunk intersections on a fake source and sink. The carry comparison exercises a simpler alternative using contiguous stripes and retained overlap. All three use synthetic model responses. Stop here if you only need the CPU checks.

## Prepare the GPU comparison

The measured system used Windows x64, CPython 3.12.16, an RTX 5080 Laptop GPU, Torch 2.9.1+cu128 with CUDA 12.8, NumPy 2.5.5, Zarr-Python 3.5.0, numcodecs 0.18.0, Pillow 13.0.0 and psutil 7.2.2. The online surface preparation also uses Requests. Provide the packages in one environment that works without the user site directory. Use a Windows interpreter executable in the environment. The example wheelhouse in the [operator guide](USAGE.md) is optional.

1. In this same checkout install [both provider layouts and both checkpoints](USAGE.md#install-the-providers-and-weights). Check that the two copies of `hecate_shared_output.py` are identical. Review all provider code before use.
2. Review the [source and terms](inputs.md) and [fixed input choice](INPUT_LOCK.md). Follow [PREPARE.md](inputs/PREPARE.md) inside this checkout's `inputs/` directory. Online preparation retrieves about 2.86 GB of source objects plus metadata and needs 8 GiB of free space. For a repeat with no further download, keep the prepared arrays, local acquisition records and original cache together. `inputs/verify_inputs.py` compares against your verified local acquisition. New downloads reproduce the procedure and may reflect later source changes.
3. Return to the project root. Keep `inputs/fine.zarr` and `inputs/coarse.zarr` unchanged. Verify the header fields and the complete chunk set against your local acquisition. Save the printed digest to check against a later run. A clean repeat needs no previous prediction directories.

```powershell
Invoke-HecatePython -B inputs/verify_inputs.py
```

Run on external power with exclusive access to the GPU. Leave at least 12 GiB free on the run volume before each trial and allow additional space for retained outputs. The worker checks for 12 GiB free VRAM and limits the Torch allocator to 67% of GPU memory. The monitored launcher stops a worker above 11.5 GiB sampled process-tree RSS or after 1,200 seconds. Allow headroom for the launcher, the OS, verification and allocator overhead. These guards apply to the monitored runs. The small in-process validation has no separate monitor.

### Make a fresh workspace

Run these commands once in the same PowerShell session. Each directory must be unused. Keep all logs and derived files private. Do not reuse partially generated fixtures.

```powershell
foreach ($folder in 'runs','trial','temp') {
    if (Test-Path -LiteralPath $folder) { throw "Use a fresh checkout. Already present $folder" }
}
foreach ($folder in 'runs','trial','temp','temp/cache') {
    New-Item -ItemType Directory -Path $folder | Out-Null
}
```

The following environment setup is per PowerShell session. On a resumed checkout, skip directory creation, restore the same interpreter, core list and thread settings, verify original inputs with `inputs/verify_inputs.py` and check prior comparisons before proceeding. Launch only jobs in fresh, unused destinations. Do not combine pre-restart and post-restart times as one continuous series.

```powershell
$env:HECATE_ROWS_PYTHON = $PythonExe
$env:PYTHONNOUSERSITE = '1'
$env:PYTHONUTF8 = '1'
$env:CUDA_VISIBLE_DEVICES = '0'
$env:CUDA_MODULE_LOADING = 'LAZY'
$env:CUDA_CACHE_PATH = (Join-Path (Get-Location) 'temp/cache')
$env:TEMP = (Join-Path (Get-Location) 'temp')
$env:TMP = $env:TEMP
$env:TMPDIR = $env:TEMP
Invoke-HecatePython -B -c "import torch, psutil, zarr, PIL, numcodecs; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); print(torch.cuda.get_device_name(0))"
```

The commands below use the following methods. All large cases use BF16 and half-patch XY stride. Fine uses forward 2.399 µm with batch two. Coarse uses reverse 9.596 µm with batch eight. No method chooses its own batch or orientation.

| Code | Method |
| --- | --- |
| M | [Released Hecate](https://huggingface.co/scrollprize/hecate/tree/9cb86e500e944b11a06a7020403cde5dffb5bcb2), two passes |
| P | [Paired proposal](https://huggingface.co/scrollprize/hecate/tree/24a28567c71ef9dd954a3367779c5f8a3481ad78), shared features and disk-backed sums |
| S | Row accumulation and final chunk writes |
| D | Same reader, head calls, depth selection, quantization and writer as S, with complete float32 sums in RAM |

### Check the small cases first

```powershell
Invoke-HecatePython -B bench/launch.py 'edge,coarse,0,MPS,0'
Invoke-HecatePython -B -c "import sys; sys.path.insert(0,'bench'); import launch; [launch.source(k,m) for k,m in [('edge','fine'),('blank','coarse'),('small','fine'),('small','coarse')]]"
Invoke-HecatePython -B bench/check_gpu.py
```

The first invocation generates the coarse edge array and runs M, P and S in separate processes. The second creates the other four arrays, including a 512 × 512 center crop of each prepared surface. The third starts a separate interpreter and checks the remaining six cases, including reverse use of the first array. It reuses imports, sets Torch's interop thread count once and reloads the model for each method. Calling the ordinary worker repeatedly in one interpreter would reset a single-use Torch setting. These are functional checks. Exclude them from benchmark timings.

Stop for any nonzero exit, missing comparison, unequal metadata, unequal decoded array or nonzero value outside the evaluated depth interval. The blank case should contain zero everywhere in both outputs. Examine each `compare.json` under `runs/`. Keep failed records.

## Fresh AC run

Use [bench/rerun.py](bench/rerun.py) for the large trials. It takes the spacing label, method and suffix. Use `--plan` to inspect reference names without launching a job. On Windows the launcher checks AC at startup and restricts its own process to the first three available logical CPUs, or fewer if necessary. To set a different fixed list, assign `HECATE_ROWS_CORES` one to three distinct allowed IDs separated by commas before the first run. Record that choice. The measured AC environment used `6,8,10`. No global settings are changed. Monitor power and contention throughout. Losing AC invalidates a matched timing comparison.

```powershell
Invoke-HecatePython -B bench/rerun.py fine S 10 --plan
Invoke-HecatePython -B bench/rerun.py fine S 10
Invoke-HecatePython -B bench/rerun.py fine D 10
Invoke-HecatePython -B bench/rerun.py coarse P 10
Invoke-HecatePython -B bench/rerun.py coarse S 10
Invoke-HecatePython -B bench/rerun.py coarse D 10
Invoke-HecatePython -B bench/rerun.py fine P 10
```

Start with S10 for fine and P10 for coarse. Both start without an earlier reference. D10 and P10 for fine are compared to fine S10. S10 and D10 for coarse are compared to coarse P10. A fresh process produces a new `runs/main-<spacing>-<reverse>-<method><suffix>/` for every trial. Check the output bundle, `monitor.json`, `stats.json` and, when a reference exists, `compare.json`. Later trials compare to that spacing's P10. Existing destinations are refused.

### Verify the products independently

For additional verification after all six trials, run both decoders on each matched P10/S10 pair. The first reads compressed chunks and reports file digest differences separately. The second uses the Zarr library in logical Z,Y,X order and checks both evaluated intervals. PNG decoding can require image-sized memory outside the measured process.

```powershell
foreach ($prefix in 'main-fine-0','main-coarse-1') {
    $reference = "runs/$prefix-P10/bundle"
    $candidate = "runs/$prefix-S10/bundle"
    Invoke-HecatePython -B bench/compare.py $reference $candidate
    Invoke-HecatePython -B bench/recheck.py $reference $candidate
}
```

Require `ok=true`, identical decoded PNG and 3D values, and equal metadata. Report any differences in container bytes separately. Missing zero-filled chunks are part of the logical comparison.

### Optional timing rotations

The first six trials suffice for a capacity and parity check. For matched timing, complete both additional rotations sequentially with unchanged settings. The strings below specify the per-size method order. All three rounds must complete without contention before comparing speed.

```powershell
foreach ($mode in 'D','P','S') { Invoke-HecatePython -B bench/rerun.py fine $mode 11 }
foreach ($mode in 'S','D','P') { Invoke-HecatePython -B bench/rerun.py coarse $mode 11 }
foreach ($mode in 'P','S','D') { Invoke-HecatePython -B bench/rerun.py fine $mode 12 }
foreach ($mode in 'D','P','S') { Invoke-HecatePython -B bench/rerun.py coarse $mode 12 }
```

For a separate optional check against the released two-pass implementation, use `Invoke-HecatePython -B bench/rerun.py fine M 20` and `Invoke-HecatePython -B bench/rerun.py coarse M 20` after both P10 jobs complete. Retain failures and report omissions. Do not silently replace a slow trial.

## Interpret the measurements

- Use `monitor.json` wall seconds for launch through shutdown, including imports, checks, loading, inference and writing. Array acquisition and comparisons are separate. Cache state is uncontrolled. Apply [the comparison thresholds](PROTOCOL.md) to completed trials. D isolates the cost of retiring rows. P also differs in input reads, output writes and scratch storage.
- Process-tree RSS samples can double-count shared pages. A process high-water mark can be missed for a short-lived worker. Mapped lengths can already contribute to RSS. Keep these measures separate from CUDA allocated and reserved bytes.
- `blend_mapped_bytes` sums writable mappings, including the 2D result. P holds all four simultaneously. M runs sequentially. On Windows directory enumeration can report stale lengths. For an optional instantaneous cross-check, run `python -B bench/observe.py runs/main-fine-0-P10` from another shell **while fine P10 is active**, once its scratch files exist. It appends a local snapshot of logical and allocated bytes. A sample after cleanup cannot establish the peak.
- LocalStore counters record library operations. S and D bypass LocalStore for fresh chunk writes, so read `chunk_files` and `encoded_bytes` instead. Metadata is excluded. Counter overhead scales with the number of requests. These values do not measure physical device traffic.
- On the coarse field the D worker's recorded array estimate omits 5.0625 MiB of quantization workspace. The standalone planner already includes this in `dense_planned_arrays`. D can finalize 256 rows at once where S retires at most 64. Use observed process memory for comparisons.

See [input provenance](inputs.md), [small-case measurements](NOTES.md) and [related implementations](prior.md). Follow the [CC BY-NC 4.0 terms](https://creativecommons.org/licenses/by-nc/4.0/) for the selected surface and derived results. Credit Giorgio Angelotti and coauthors, the original contributors, the [Vesuvius Challenge](https://scrollprize.org/data#how-to-cite) and ESRF Grenoble.

## Distribution details

The public copy names its interpreter and optional core settings `HECATE_ROWS_PYTHON` and `HECATE_ROWS_CORES`. The small GPU test now runs only when invoked as a script. Its ordered test body is unchanged. The reference array check uses your own cache and source receipts. No private scan checksums, local job logs or predictions are distributed.
