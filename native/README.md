# Run the full native PHerc. 9B surface locally

[See the measured export and official comparison](RESULTS.md) for memory, storage, run time and the exact area checked.

**Test status.** A real Windows preflight passed. A later full-field attempt stopped after a separate supervisor failed a monitoring check. The [completed field measurements](RESULTS.md#what-the-public-commands-reproduce) used the earlier numerical worker under different supervision.

Start at the [project root](../README.md), with `native/` beside `hecate_rows.py`. Use a trusted checkout and preserve the published files and LF line endings. Already have two accepted exports? Go to the [S and C comparison](COMPARE.md#compare-the-two-completed-native-exports).

## Inspect the plan without a model or data

These three commands use only the standard library on Windows or Linux. Here `python` means a trusted 64-bit CPython 3.12 interpreter. They start no job and require no scan, model or GPU.

```sh
python -I -B native/run.py
python -I -S -B native/read_counts.py
python -I -S -B native/cores.py
```

The first command prints the full-field plan. The second checks selected totals from the [comparison table](native-comparison.csv). A nonzero reported change rules out a match even when the arithmetic succeeds. The third prints the [three-band geometry](CORES.md). `M_last` in the table is the tail job. All three regions include 109 planes, of which 62 are evaluated.

Use a trusted checkout for every step. The launcher imports its own helpers before it checks worker files. If file checks fail, compare the actual bytes with a fresh checkout. Git can treat line endings as equivalent even when the digests differ. Preserve the provider notice yourself. The launcher checks that it exists.

**S** streams finished rows. Optional **C** carries overlap between 256-row stripes. Each explicit run uses one fresh worker for the complete field. Both use the 2.4 µm checkpoint, forward depth, BF16, 256-pixel square windows, stride 128 and batch two. There are 18,810 scheduled windows in 9,405 groups before blank filtering. The launcher checks the published worker files. See the [carry replay notes](../carry_case/REPLAY.md) for the earlier comparison.

The [source verifier](SOURCE.md) also works on Linux. The guarded preflight and S/C launches require Windows x64. Checking prior bands with `native/cores.py plan --after first` or `--after center` also needs NumPy.

## Choose one Windows interpreter

Stay at the checkout root in one PowerShell session. For a real preflight or run, use the [six measured package versions](../REPRODUCE.md#prepare-the-gpu-comparison) in one 64-bit CPython 3.12 environment. The [demo packages](../requirements-demo.txt) omit Torch and psutil. Choose **one** setup path.

- **New environment.** Follow both blocks of the [optional Windows wheel recipe](../wheels/README.md). The second downloads packages and sets `$PythonExe` on success. Skip the existing-environment block below.
- **Existing virtual environment.** Edit the absolute path in the block below. Double any apostrophe in a single-quoted path. Use a trusted standard Windows venv. Paste the entire block, including the leading dot and braces. This checks interpreter identity and architecture only.

```powershell
. {
    $PythonExe = $null
    $ErrorActionPreference = 'Stop'
    $VenvPython = 'C:\Private Work\field312\Scripts\python.exe'
    if ($VenvPython -notmatch '^[A-Za-z]:\\.+\\Scripts\\python\.exe\z' -or
        -not (Test-Path -LiteralPath $VenvPython -PathType Leaf)) {
        throw 'Set the absolute path to the venv interpreter.'
    }
    $IdentityCheck = @'
from pathlib import Path
import sys, sysconfig
if not (sys.implementation.name == 'cpython' and sys.version_info[:2] == (3, 12)
        and sys.version_info.releaselevel == 'final' and sysconfig.get_platform() == 'win-amd64'
        and sys.prefix != sys.base_prefix
        and Path(sys.executable) == Path(sys.argv[1]) == Path(sys.prefix) / 'Scripts' / 'python.exe'):
    raise SystemExit('Expected a Windows x64 CPython 3.12 venv')
print('verified')
'@
    $IdentityReply = & $VenvPython -I -B -c $IdentityCheck "$VenvPython"
    if ($LASTEXITCODE -ne 0 -or $IdentityReply -isnot [string] -or $IdentityReply -cne 'verified') {
        throw 'Interpreter selection failed.'
    }
    $PythonExe = $VenvPython
    $PythonExe
}
```

Paste each block as a unit and stop on error. Neither setup changes PATH. Keep `$PythonExe` for the launcher and its worker. In linked PowerShell examples, replace the command `python` with `& $PythonExe`, including after a pipe or assignment. For example, use `| & $PythonExe -I -B - $inventory` and `$pairText = & $PythonExe -I -B bench/compare.py` with the original arguments. Skip any step that rediscovers Python on PATH.

### Read the memory and disk plan

To see the components of the dry plan above, run the [size planner](../plan_memory.py) from the project root with Python 3.12 and NumPy. This needs no surface, weights or GPU.

```powershell
& $PythonExe -I -B plan_memory.py --shape 109 14682 21231 --chunk-y 128 --spacing-um 2.401 --stride 128 --batch-size 2
if ($LASTEXITCODE -ne 0) { throw 'Memory planning failed.' }
```

Keep `--chunk-y 128`. Omitting it raises the Rows estimate by 332 MiB. Compare the totals under `arrays_bytes` in the native dry plan.

| Method | Planned host arrays | How to check the bytes |
| --- | ---: | --- |
| Rows | 2,419 MiB | `bytes.stream_planned_arrays` |
| [Carry](../design/carry.md) | 2,765 MiB | `bytes.carry_main_with_tile` plus `input`, `batch_buffers` and `quantize` from `dense_arrays_bytes` |

These totals round up to whole MiB. Both methods avoid temporary blend files. Allow additional RAM for the model, runtime and codecs.

`bytes.paired_cli_logical_scratch` describes the [paired proposal](../prior.md). Its temporary mappings would span 76.93 GiB. The [released two-pass CLI](../extension/STOCK.md) would peak at 75.48 GiB on the depth pass (260 × 14,682 × 21,231 bytes). File lengths alone cannot predict RAM use or allocated disk space. Budget separately for the input and complete output. The native launcher requires 62 GiB free on the job drive after setup.

For smaller jobs using the existing CLIs, the [strip planner](SPLIT.md) gives input rows and output ownership at your chosen mapping limit. It preserves the shifted final patch and batch partners.

### Optional GPU check before staging the input

Skip this step for a CPU-only preflight. If you intend to run S or C, use it only with permission and exclusive access to the GPU. It queries the driver and PyTorch and can initialize a CUDA context. It needs no input, provider code or checkpoint.

```powershell
$probe = @'
import sys
sys.path.insert(0, 'native')
from job_guard import board
with board():
    import torch
    if not torch.version.cuda or not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit('PyTorch did not report CUDA and BF16 support')
    if torch.cuda.mem_get_info()[0] < 12 * 2**30:
        raise SystemExit('Need 12 GiB free after CUDA setup')
    print(torch.__version__, torch.cuda.get_device_name(0))
'@
& $PythonExe -I -B -c $probe
if ($LASTEXITCODE -ne 0) { throw 'Check the GPU, driver and PyTorch before staging the input.' }
```

This tests the launcher's single-board and memory checks, then checks free memory again through Torch. It cannot establish exclusive access or guarantee the model will fit.

## Verify the source independently

Use array **0** of the [PHerc0009B T2 render](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0009B/segments/20250510172804/surface-volumes/2.401um-0.35m-77keV-volume-20250820154339-t2.zarr/.zattrs) for segment `20250510172804`. Preserve the full 2.401 µm isotropic field in original order. The older [whole-field replay](../extension/REPLAY.md#prepare-local-inputs) used a pooled, reversed 9.604 µm input.

Supply the **bare level-0 array directory** containing `.zarray` and `0/Y/X` chunk files. The second zero in a source path ending in `/0/0/Y/X` is the depth chunk index. Keep the inventory outside the array.

| Check | Required |
| --- | --- |
| Z × Y × X | 109 × 14,682 × 21,231 unnormalized uint8 values |
| Zarr v2 | C order, chunks 109 × 128 × 128, slash separator, zero fill, no filters or compression |
| Address inventory | 18,092 stored chunks and 998 intentional omissions across 115 × 166 addresses |
| Payload | 1,785,856 bytes per stored chunk, 32,309,706,752 bytes total plus header |

Verify the source identity, pitch, exact addresses, intentional omissions and file contents against an independent authorized acquisition record. Zarr can silently substitute zeros for a lost chunk. Stop if you lack trustworthy evidence. A fresh checksum of an unchecked download cannot supply that evidence.

For `--expect-sha256`, use the SHA-256 of concatenated ASCII records `relative-key\nlowercase-file-sha256\n` from that independent record. Each `\n` is one LF. Include `.zarray` first, then present `0/Y/X` keys in numeric Y then X order, including stored all-zero chunks. Use exact file bytes. The historical run used the original 208-byte header. A compact 167-byte rebuild requires its own independent digest and a separate replay. The [source check](SOURCE.md) explains how to form the expected value and covers the required absence of all partial boundary tiles. The verifier checks equality to the supplied digest. It cannot establish provenance by itself.

Complete the [independent source check](SOURCE.md#example-with-a-trusted-inventory) with the selected interpreter. Keep `$inputRoot` and `$expected` from a successful verification in this session. Never use an unchecked local copy to derive its own expectation.

## Prepare one private workspace

**For both `--check` and `--run`** provide the authorized source and the [offline provider files](../USAGE.md#install-the-providers-and-weights) at `ref/LICENSE`, `ref/main/hecate.py`, `ref/main/hecate_shared_output.py` and `weights/hecate_2.4um.pth`. No other replay jobs are prerequisites.

- Start with at least **32 GiB of available physical RAM and 62 GiB free on the job drive** after staging. The fixed local drive needs 4 KiB allocation units. Each run allows 22 GiB of workspace while keeping 40 GiB free. Budget separately for retained results.
- Keep the input unchanged. Use one writer and stable local directories without links. Choose unused output names under an existing parent outside the input and software trees.

**For `--run` only**, start on mains and reserve one exclusively available NVIDIA board at CUDA device 0 without remapping. NVML must load from System32. The guard requires compute capability major 8 or higher, at least 12 GiB free and at most 12 GiB used on the board. The BF16 worker checks for 12 GiB free again after CUDA setup. The launcher samples total board usage and cannot identify other GPU users.

Windows must allow a suspended worker to be assigned to a private Job Object before resumption. Mains checks happen at startup. Record later power changes separately. Keep the console open and use Ctrl+C to cancel. The launcher selects up to three permitted logical CPUs for the worker. The older benchmark’s interpreter and CPU overrides have no effect here.

The sampled limits are a 22 GiB available physical RAM floor, 11.5 GiB process-tree RSS ceiling, 12 GiB board usage ceiling, and up to a 22 GiB drop in free disk while maintaining a 40 GiB reserve. The worker also reports CUDA allocated and reserved peaks. Sampling cannot guarantee headroom between checks. Check quotas and competing activity independently. The worker uses one numerical thread and two Zarr workers.

## Check without starting a worker

Continue in the same PowerShell session. Use single-quoted output paths without trailing slashes and double any internal apostrophe. This preflight checks the S destination. C needs its own unused name if you run it later. Keep the terminal and command lines private because the digest can appear in process arguments.

`--check` reads both sets of worker files, the providers, checkpoint and full source. It imports the audit dependencies and locates Torch without importing it. It checks RAM and disk without creating a job or using the GPU. It does not exercise CUDA, NVML, mains detection or worker containment.

```powershell
. {
    $Source = $OutS = $OutC = $null
    $ErrorActionPreference = 'Stop'
    if ($expected -isnot [string] -or $expected -cnotmatch '\A[0-9a-f]{64}\z') {
        throw 'Verify the independent inventory first.'
    }
    $VerifiedRoot = (Resolve-Path -LiteralPath $inputRoot).ProviderPath
    $NewS = '../native-S'
    $NewC = '../native-C'
    if ($VerifiedRoot -match '[\\/]\z' -or $NewS -match '[\\/]\z' -or $NewC -match '[\\/]\z') {
        throw 'Use folder paths without trailing slashes.'
    }
    $CheckText = & $PythonExe -I -B native/run.py --check --input "$VerifiedRoot" --out "$NewS" --expect-sha256 "$expected"
    if ($LASTEXITCODE -ne 0 -or $CheckText -isnot [string] -or [string]::IsNullOrWhiteSpace($CheckText)) {
        throw 'Preflight failed.'
    }
    $CheckReply = $CheckText | ConvertFrom-Json
    if ($CheckReply.mode -isnot [string] -or $CheckReply.mode -cne 'check' -or
        $CheckReply.status -isnot [string] -or $CheckReply.status -cne 'ok' -or
        $CheckReply.gpu_checked -isnot [bool] -or $CheckReply.gpu_checked) {
        throw 'Unexpected preflight response.'
    }
    $Source = $VerifiedRoot
    $OutS = $NewS
    $OutC = $NewC
    $CheckText
}
```

Expect one response with `mode=check`, `status=ok` and `gpu_checked=false`. Each explicit run repeats verification for its own method. The standalone source verifier has no timeout. The launcher rereads the source for `--check` and each `--run`. It rejects verification times over 600 seconds after the verifier returns. This cannot interrupt a blocked read.

## Opt in to one run

Run S only when ready. Stay in the same shell and run one block at a time. The worker timeout defaults to 5,400 seconds. `--timeout-seconds` accepts an integer from 1 through 5,400. No run starts another automatically.

**Optional host memory report.** To require the [Windows memory counters](HOST-PEAKS.md), add `--host-peaks` once before `--input` in the S or C command you intend to use. Choose the setting before starting that run. The extra monitoring can affect timing. The flag applies only to `--run`.

Capture the single JSON line privately, separately from stderr. The launcher does not copy this report into `stats.json`. With this option require `host_peaks.schema` equal to 1 and all [completion checks](#check-the-result). A virtual environment can make the direct child a small launcher. Use `max_member_peak_working_set_bytes` for the highest individual member and `guard_sum_rss_bytes` for the largest sampled guard sum. They measure different quantities.

```powershell
& $PythonExe -I -B native/run.py --run S --input "$Source" --out "$OutS" --expect-sha256 "$expected"
if ($LASTEXITCODE -ne 0) { throw 'S failed. Keep incomplete files isolated.' }
```

[Check the S result](#check-the-result) before continuing. For an **optional C comparison**, recheck capacity with S retained, confirm `$OutC` is unused and start C separately. Apply the same completion checks to C.

```powershell
& $PythonExe -I -B native/run.py --run C --input "$Source" --out "$OutC" --expect-sha256 "$expected"
if ($LASTEXITCODE -ne 0) { throw 'C failed. Keep incomplete files isolated.' }
```

## Check the result

Require exit code 0, one JSON response on stdout and no `OUT/INCOMPLETE` marker. The response must report the requested `mode` (S or C) and `status=ok`. Child progress goes to stderr. A response alone is insufficient. The launcher creates the marker before dispatch and removes it only after flushing the success JSON. Reject a missing or nonzero exit even if the marker is absent. Check for `OUT/stats.json` and a complete `OUT/bundle/` containing `image.png`, `image.json` and `volume.zarr`. Never resume from partial files or treat them as a reference. Use a fresh destination after a failure. The worker's private temp/cache area is under `OUT/tmp`. Keep your independent source and run evidence. The worker's stats do not bind the source digest.

**Paths.** Give paired readers `OUT/bundle`. For the [optional three-region comparison](CORES.md#3-compare-the-three-completed-jobs-together) give `native/cores.py compare` the accepted S **job root** with `--s "$OutS"`. The S launcher does not start any M jobs. Prepare and monitor all three official M jobs separately. Reject any S, C or M root containing `INCOMPLETE`.

The 21,231 × 14,682 PNG and full-depth Zarr hold separate learned heads. Divide bytes by 255 for quantized scores. Input Z [22, 86) feeds the model. Only [23, 85) is evaluated in the 3D output. The other 47 planes are unscored zeros. A verified export can omit all-zero output chunks. For a [profile query](../profiles/README.md#query-a-large-local-map) on a trusted complete bundle, run `profiles/profiles.py` from the checkout root with `--max-pixels 311713542` and allow room for the full grayscale decode.

One inference pass reads the source through the public worker. Source verification and output validation cost additional reads. The post-run check rereads 18,970,836,992 bytes from the selected 64 planes and builds a roughly 297 MiB support mask. It checks active windows and groups, rejects nonzero scores outside support, verifies metadata and PNG, decodes stored chunks, checks padding and the evaluated interval, and reconciles file counts and encoded lengths. It checks elapsed time during readback against 1,800 seconds. Results include worker counters in `stats.json`. They do not measure total preparation or validation work.

Matching counters alone cannot demonstrate identical predictions. Compare metadata and decoded values including implicit zeros separately. S and C share model calls and the writer, so agreement tests accumulation and export. It cannot establish ink accuracy or independent model parity.

Try the optional [generated depth shift](COMPARE.md) to see how one supported score can move within the evaluated interval. After both S and C pass their audits, use the [comparison for two completed jobs](COMPARE.md#compare-the-two-completed-native-exports) to check decoded predictions and review storage differences.

## Generated checks

The [host memory tests](HOST-PEAKS.md#try-the-counters-without-a-model) include a portable mock and an optional exercise that uses real Windows processes. Neither uses a GPU.

Run these tests from the checkout root with the [demo packages](../requirements-demo.txt). They need no provider, weights or GPU. The short-name test is Windows-only. The generated output test uses synthetic native-size output and about 700 MiB of RAM. Keep the temporary directory outside the checkout. The tests substitute the worker and hardware controls. No real inference or live GPU watchdog is tested.

```powershell
$suites = @(
    'native_plan', 'dispatch', 'checks', 'job_guard', 'generated',
    'verify_source', 'cores', 'boundary', 'reject', 'strips', 'counts'
)
foreach ($suite in $suites) {
    & $PythonExe -I -B "native/test_$suite.py"
    if ($LASTEXITCODE -ne 0) { throw "Failed suite $suite" }
}
```

Keep inputs, checksums, predictions, queries and logs private. Follow the [field credits and noncommercial terms](../extension/README.md#scope-and-credits) for Angelotti et al., the Vesuvius Challenge, ESRF Grenoble and the surface contributors. The [Hecate release and shared-output proposal](../USAGE.md#install-the-providers-and-weights) retain their respective credits. The native tools, examples, reports and documentation were prepared with AI assistance.
