# Check the same prediction at the same coordinate

A complete export can still place a score at the wrong depth. First try the generated example. The [procedure for two completed exports](#compare-the-two-completed-native-exports) follows it.

For PowerShell, stay at the trusted checkout root in the same session. Keep the [selected interpreter](README.md#choose-one-windows-interpreter) in `$PythonExe`. In portable examples, use `& $PythonExe` in PowerShell wherever the command is `python`.

## Can a passing check miss a depth change?

From the project root, use a fresh Python 3.12 process with the [demo packages](../requirements-demo.txt). This optional exercise generates one sparse example and a byte-for-byte copy in a temporary directory. It accepts no paths or options and needs no scan, checkpoint or GPU. Allow about 1 GiB of free RAM for the process and time for two comparisons across 524,726 logical tile positions each.

```sh
python -I -B native/depth_shift.py
```

**The last corner has invented support.** The real native source omits the partial boundary chunk at this location, so a supported nonzero score here is possible only in this exercise.

First the exercise confirms that the copy matches the original. Then it moves one stored tile in the copy from depth 84 to 83. Its only nonzero value stays at the same supported pixel. The individual checks both passed with two active windows, two simulated calls and two stored tiles totaling 93 encoded bytes in the tested environment. The paired comparison finds an unchanged map and exactly two changed volume values.

| X | Y | Native Z | Original | Shifted |
|---:|---:|---:|---:|---:|
| 21,230 | 14,681 | 83 | 0 | 1 |
| 21,230 | 14,681 | 84 | 1 | 0 |

Both depths lie within the evaluated interval. The absent tile supplies zero on opposite sides of the comparison. The check on one bundle can verify that the location has input support without knowing the correct depth. Comparing both bundles detects the change. The lesson exits successfully only when the expected difference is found.

The example simulates input chunks and worker records and substitutes the host-capacity check. For a real comparison, keep a trusted original and independent evidence that both exports completed. Agreement alone cannot establish whether ink is present.

## Compare the two completed native exports

Use two separate, successfully audited S and C jobs on the same verified source. Keep the inputs, outputs and private evidence unchanged. From the trusted checkout root in the same PowerShell session, use the job directories `$OutS` and `$OutC`. Use stationary, trusted local bundles only. The comparator temporarily lifts Pillow’s large-image guard. The two decoded maps alone need about 595 MiB. Allow roughly 1 GiB of available memory for the comparison process, with additional room for the system and other work. This is a planning estimate. Paste the block as a unit, including the leading dot and braces.

```powershell
. {
    $pair = $pairText = $null
    $ErrorActionPreference = 'Stop'
    $scJobs = @{ S = $OutS; C = $OutC }
    $scBundles = @{}
    foreach ($scArm in 'S','C') {
        $scJob = $scJobs[$scArm]
        if ([string]::IsNullOrWhiteSpace($scJob)) { throw 'Set both job roots.' }
        if (Test-Path -LiteralPath (Join-Path $scJob 'INCOMPLETE')) { throw 'Incomplete job.' }
        $scStats = Get-Content -LiteralPath (Join-Path $scJob 'stats.json') -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($scStats.mode -isnot [string] -or $scStats.mode -cne $scArm) { throw 'Wrong job mode.' }
        $scBundles[$scArm] = (Resolve-Path -LiteralPath (Join-Path $scJob 'bundle')).ProviderPath
    }
    if ($scBundles.S -eq $scBundles.C) { throw 'Use two distinct bundles.' }
    $pairText = & $PythonExe -I -B bench/compare.py "$($scBundles.S)" "$($scBundles.C)"
    if ($LASTEXITCODE -ne 0 -or $pairText -isnot [string] -or [string]::IsNullOrWhiteSpace($pairText)) {
        throw 'Mismatch or invalid comparison. Inspect $pairText if available.'
    }
    $scReport = $pairText | ConvertFrom-Json
    $scCount = $scReport.file_digest_mismatches
    $scSide = Get-Content -LiteralPath (Join-Path $scBundles.S 'image.json') -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($scReport.ok -isnot [bool] -or -not $scReport.ok -or ($scReport.nonempty_arrays -join ',') -cne '2,2' -or
        $scSide.reverse_z -isnot [bool] -or $scSide.reverse_z -or $scSide.sampling_um -ne 2.401 -or
        $scSide.stride -ne 128 -or $scSide.precision -cne 'bf16' -or $scSide.checkpoint -cne 'hecate_2.4um.pth' -or
        ($scSide.shape_yx -join ',') -cne '14682,21231' -or $scReport.png.sites -ne 311713542 -or
        $scReport.volume.sites -ne 33976776078 -or $scReport.volume.outside_interval_planes -ne 47 -or
        ($scCount -isnot [int] -and $scCount -isnot [long]) -or $scCount -lt 0) {
        throw 'Invalid report, empty head or unexpected native layout.'
    }
    if ($scReport.volume.one_absent_chunks -ne 0) { throw 'One-sided missing tile. Recheck both native audits.' }
    $pair = $scReport
    "Compared files with different content or presence = $scCount"
}
```

On success, `$pair` reports matching metadata and decoded values for both heads, with nonzero values in each head and zeros outside the evaluated depth interval. The comparison covers 311,713,542 map pixels and 33,976,776,078 volume positions, including implicit zeros. On failure, stop. Keep `$pairText` private if a report was returned.

Only a **zero file-difference count** adds matching digests for the PNG, the three metadata files and the stored tiles at matching keys. Different encodings can represent the same values. A stored all-zero tile can match an absent tile in the general comparator. Native audits require each stored tile to contain a nonzero value and have zero padding, so a one-sided omission after decoded agreement requires investigation.

The comparison relies on the original audits for source identity, input support, padding, worker counters and completion. S and C share a model and writer. Agreement checks the two accumulation methods on this field. It cannot establish ink accuracy or agreement with an independent model.

See the [native workflow](README.md) for setup, audits and credits. AI-assisted guide and example.
