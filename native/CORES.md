# Compare three native regions with the released two-pass CLI

Use this optional check after a successful [full Rows job](README.md) on PHerc0009B T2, segment `20250510172804`. S is the complete Rows result. M is the released Hecate command run separately on three disjoint bands with extra context around the scored rows. Compare the flat PNG and full-depth Zarr volume separately. The check covers **1,370 of 14,682 rows (9.331%)** across the full width. It cannot certify the other rows, floating-point logits, model accuracy or a speedup.

For PowerShell, stay at the trusted checkout root in the same session. Keep the [selected interpreter](README.md#choose-one-windows-interpreter) in `$PythonExe`. In portable examples, use `& $PythonExe` in PowerShell wherever the command is `python`.

From the [project root](../README.md), use 64-bit CPython 3.12. The command below prints the geometry using only the standard library. It reads no input and starts no job. For a generated rehearsal see the [native tests](README.md#generated-checks). Use the same environment as S for a real comparison.

```sh
python -I -B native/cores.py
```

The [full-field plan](README.md) shows `"mode": "dry"` and 18,810 windows. In the geometry plan, check `"executed": false` and find `center`. Its `input_y` covers rows 6912 through 7679. The outer 256 rows on each side supply context, called the **halo**. Compare only `s_y` in the full field with `m_y` in the strip. Row 7180 becomes 7180 − 6912 = 268. Row 7424 is outside the comparison because the upper bound is excluded.

The `tail` strip has 14,682 − 13,824 = 858 rows. Its last 256-row patch starts at 858 − 256 = 602. Stopping at the previous stride position, 512, misses 90 rows.

The [generated checks](test_cores.py) show why the distinction matters. Changing a halo output can pass. One changed map or depth byte inside the comparison fails. Wrong depth metadata invalidates the comparison even if both files agree. A match covers only 1,370 of 14,682 rows.

## 1. Keep the original inputs stationary

Use the exact bare local array, independently established digest and successful S root from the [native instructions](README.md). Keep `$Source`, `$Expected` and `$OutS` from that PowerShell session. `$Expected` is the same variable as `$expected`. Require S exit 0, its `ok` response, its output audit and no `INCOMPLETE` marker. Use local, unlinked paths and no concurrent writers. Keep the data, digests, plans, outputs, checkpoints and logs private.

The [source verifier](SOURCE.md) checks the original bytes against a separately trusted address inventory. The original 208-byte header and the rebuilt 167-byte header require different digests. Use the exact parent encoding and digest verified for this S run throughout. A checksum invented from an unknown download cannot establish provenance. Stop if the input, software or custody changed.

Choose a fresh controls directory outside all inputs, outputs and software.

```powershell
$Controls = [IO.Path]::GetFullPath((Join-Path (Get-Location) '../native-M-controls'))
& $PythonExe -I -B native/cores.py prepare --input "$Source" --expect-sha256 "$Expected" --out "$Controls"
if ($LASTEXITCODE -ne 0) { throw 'Preparation failed. Preserve the partial tree separately.' }
```

Keep each unstarted band directory exactly as prepared, containing only `input.zarr`. Store logs, plans and scratch elsewhere. The planner can recognize a structural prefix without proving a job stayed within budget or produced a nonblank result. Check the worker exit and resource evidence independently for each band.

Require a zero exit, a single JSON response with status `prepared` and no `INCOMPLETE` file under `$Controls`. The marker remains until the preparation record is read back and the response is flushed. A failed preparation requires a fresh directory. Keep the failed one isolated. The tool preserves raw 109 × 128 × 128 chunks, including stored zeros and omissions. Only the Y key and array height change. A private `prepared.json` records commitments to the verified parent and its three local arrays. Keep that file out of the arrays. The prepare and compare commands both call the verifier and check translated bytes against the full parent. An in-place change during a read violates the stationary-input contract.

## 2. Save the three commands before starting any M job

Choose an unused filename in an existing private directory outside the checkout, arrays, controls and jobs. Paste the block as a unit. It saves the original JSON line in UTF-8 and verifies the saved bytes. It never starts a worker. Stop on error and preserve any partial file separately.

```powershell
. {
    $Plan = $PlanText = $PlanFile = $null
    $ErrorActionPreference = 'Stop'
    $NewPlan = [IO.Path]::GetFullPath((Join-Path (Get-Location) '../native-M-plan.json'))
    $Line = & $PythonExe -I -B native/cores.py plan --controls "$Controls" --expect-sha256 "$Expected"
    if ($LASTEXITCODE -ne 0 -or $Line -isnot [string] -or [string]::IsNullOrWhiteSpace($Line)) {
        throw 'Plan refused.'
    }
    $Doc = $Line | ConvertFrom-Json
    if ($Doc.executed -isnot [bool] -or $Doc.executed -or $null -ne $Doc.after -or $Doc.commands.Count -ne 3) {
        throw 'Expected the original three-band plan.'
    }
    foreach ($Vector in $Doc.commands) {
        if ($Vector.Count -ne 13 -or $Vector[0] -ne $PythonExe) { throw 'Unexpected worker vector.' }
    }
    $Bytes = [Text.UTF8Encoding]::new($false, $true).GetBytes($Line + "`n")
    $Stream = [IO.File]::Open($NewPlan, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::None)
    try {
        $Stream.Write($Bytes, 0, $Bytes.Length)
        $Stream.Flush($true)
    } finally { $Stream.Dispose() }
    if ([Convert]::ToBase64String([IO.File]::ReadAllBytes($NewPlan)) -cne [Convert]::ToBase64String($Bytes)) {
        throw 'Plan readback failed.'
    }
    $PlanFile = $NewPlan
    $PlanText = $Line
    $Plan = $Doc
}
```

Keep `$PlanFile` private. `$Plan.commands[0]`, `[1]` and `[2]` correspond to first, center and tail. Before each job, verify the complete vector against the trusted plan, including the absolute interpreter, worker, input, bundle and stats paths. Pass **one unchanged 13-string array** to your own approved supervisor. Never join it into shell text or replace a band name inside a path. The worker creates `bundle` and `stats.json` in the prepared band. Both names must be unused.

`plan` checks the prepared bands and compares their parent commitment with `--expect-sha256` without rereading the parent. Both `prepare` and `compare` verify the parent against the [independent expected digest](SOURCE.md#establish-the-expected-value). Use the original trusted tree. Replacing a record and its files together could fool the local check.

**No command in `cores.py` starts an inference process.** Each M vector is an individual operator action with its own resource review, guard and exit status. The [stock worker](../bench/worker.py) calls the released provider once with both output options. It runs two passes internally. It uses the fine checkpoint, 2.401 µm, forward order, 256 × 256 patches, stride 128, BF16 and batch two. Avoid the example launcher's different pitch. Keep the same driver, runtime, model, software and thread limits as S.

The M worker checks free VRAM and limits the Torch allocator. It does **not** inherit the native S launcher's process, wall-time, disk or host-memory supervision. Supply independent monitoring and cancellation for each process using the [native resource limits](README.md#prepare-one-private-workspace). Budget for retained outputs and scratch space. If the required safeguards are unavailable, leave M unrun. Missing reference jobs mean the comparison is incomplete.

The full-field launcher accepts S or C only. No supplied command connects the M plan to a running guard. If your supervisor uses [the Windows guard](job_guard.py), give it a fresh, empty working directory outside the prepared bands on the same physical volume as their outputs. It creates `tmp` there. Keep this PowerShell session at the checkout root so relative job paths still resolve.

Record successful exit and closed outputs separately. A PNG can appear before the volume pass fails. After interruption or failure, preserve all files, mark the job root `INCOMPLETE` and stop. Never delete a failure marker to claim success.

The default plan requires **all three** destinations fresh. To recover only remaining commands after an independently confirmed successful prefix, use **one** of these calls as appropriate.

```powershell
$RemainingText = $null
$RemainingText = & $PythonExe -I -B native/cores.py plan --controls "$Controls" --expect-sha256 "$Expected" --after first
if ($LASTEXITCODE -ne 0 -or $RemainingText -isnot [string] -or [string]::IsNullOrWhiteSpace($RemainingText)) { throw 'Remaining plan refused.' }
```

```powershell
$RemainingText = $null
$RemainingText = & $PythonExe -I -B native/cores.py plan --controls "$Controls" --expect-sha256 "$Expected" --after center
if ($LASTEXITCODE -ne 0 -or $RemainingText -isnot [string] -or [string]::IsNullOrWhiteSpace($RemainingText)) { throw 'Remaining plan refused.' }
```

Require the returned vectors in `$RemainingText` to match the corresponding suffix of the saved original exactly. `--after first` returns center and tail. `--after center` returns tail.

These check the confirmed prefix's records, PNG structure, metadata and volume inventory, plus preparation identities and freshness of the remaining destinations. They do not score the prior results or verify every compressed tile. A failed or uncertain prefix is ineligible. No command retries a job or authorizes replacing it.

## 3. Compare the three completed jobs together

Pass the **S job root** to `--s`. A reader that expects the PNG and volume takes `$OutS/bundle` instead. The M roots must be `first`, `center` and `tail` inside `$Controls`. Do not move or rename any of the job contents.

```powershell
& $PythonExe -I -B native/cores.py compare --input "$Source" --expect-sha256 "$Expected" --controls "$Controls" --s "$OutS"
$ComparisonExit = $LASTEXITCODE
```

| Exit | Status | Interpretation |
| ---: | --- | --- |
| 0 | `three_core_match` | Every scored uint8 value agreed and all three cores had informative support in both heads. |
| 1 | `mismatch` | At least one decoded difference, off-interval value, unsupported nonzero score or padding violation. Inspect every region. |
| 2 | `invalid` or argument error | Incomplete job, changed input, wrong metadata, inconsistent accounting, malformed file or missing dependency. No parity result. |
| 3 | `inconclusive_blank` | No counted difference, but at least one core lacked active contributors or a nonzero head. |

Retain all failures. `regions` reports each band. `totals` sums counts and takes the largest absolute error. `encoded_changed` counts different encoded tile pairs, including `explicit_vs_fill` where a stored zero and an omission decode identically. `unsupported` counts logical sites with a nonzero value from either arm over an empty source column. `outside` and `padding` count violations in both arms. Different-sized PNG files have no whole-file equality claim.

## Exactly what is measured

Rows are zero-based with exclusive upper endpoints. The input, support and comparison retain all 21,231 columns.

| Band | Parent input Y | S scored Y | M scored Y | Nominal pairs | PNG sites | Volume sites |
| --- | --- | --- | --- | ---: | ---: | ---: |
| First | [0,768) | [0,512) | [0,512) | 330 | 10,870,272 | 1,184,859,648 |
| Center | [6912,7680) | [7168,7424) | [256,512) | 248 | 5,435,136 | 592,429,824 |
| Tail | [13824,14682) | [14080,14682) | [256,858) | 413 | 12,781,062 | 1,393,135,758 |
| Total | 2,394 rows | 1,370 rows | 1,370 rows | 991 | 29,086,470 | 3,170,425,230 |

Starts advance by 128 and end at length minus 256. The tail's last local start is 602, corresponding to global 14,426. Compare the entire ordered batch whenever either member intersects a scored row. Pairing precedes blank filtering. Of 1,982 paired slots, 1,980 intersect the scores. Two extra partners start at (Y,X) = (6912,20975) and (13824,20975). Dropping either can change the effective batch. The last unpaired slots in the first and center bands touch only discarded context.

Any nonzero raw sample on Z [22,86) supports a column. The 3D comparison includes all 109 planes and requires zero on all 47 planes outside [23,85). There are 1,803,361,140 evaluated positions. The checker verifies worker settings, recorded environment, read counts and compatibility with nominal active groups. It does not observe the order of model calls. It consumes every PNG row for correct decoding and stream validation, inventories the volumes and decodes only the 54,282 aligned pairs of logical tiles in the scoring regions. Missing keys have the declared zero fill. The final tile row has 90 valid rows and the final tile column has 239 valid columns.

The source payload alone costs 32,309,706,752 bytes per full verification. Let B be the bytes copied to all three inputs, at most 5,303,992,320 for the verified edge omissions. Preparation reads the full payload plus 2B and writes B. Each plan rereads B. Comparison reads the full payload plus 2B before checking outputs. These figures exclude headers, filesystem overhead and the worker runs. The two-pass worker requests 6,620, 6,620 and 8,606 input chunks, including misses. Account for all work separately. Comparisons of runtimes across these different field sizes would be misleading.

For a whole-field S/C check, follow the [comparison for two completed native exports](COMPARE.md#compare-the-two-completed-native-exports). C shares the model and writer with S. Their agreement cannot establish whole-field agreement with M.

See [native usage and credits](README.md) for provider and data conditions. This guide and its examples were prepared with AI assistance.
