# Replay the two additional Hecate Rows comparisons

Run PowerShell from the directory containing `hecate_rows.py`. This adapter checks six published program files byte for byte. Keep their line endings. With CPython 3.12, this command prints the job order and settings without reading arrays, importing the GPU stack or creating files.

```powershell
python -I -B extension/replay.py
```

## Prepare local inputs

Use independently verified, stationary copies outside the checkout. The script downloads nothing. Read the [source credits and conditions](README.md#scope-and-credits) first. All ranges are half-open. Both inputs preserve the rendered Z order.

| Under `../field-inputs/` | Render and preparation | Z,Y,X | Stored chunks | Payload bytes |
| --- | --- | --- | ---: | ---: |
| `coarse.zarr` | [PHerc0009B T2](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0009B/segments/20250510172804/surface-volumes/2.401um-0.35m-77keV-volume-20250820154339-t2.zarr/.zattrs), segment 20250510172804, full L2 XY. Average Z [13,97) in consecutive groups of four in float32. Round ties to even, then cast to uint8. | 21 × 3671 × 5308 | 1,205 of 1,218 | 414,597,120 |
| `fine.zarr` | [PHerc1667 T2 w012](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1667/segments/20251206103305-w012_20251206103305555_flatboi/surface-volumes/2.399um-0.22m-78keV-volume-20251217075048-t2.zarr/.zattrs), segment 20251206103305, L0 Y [19200,20224), full X and Z. Rebase chunk rows 150–157 to 0–7. | 109 × 1024 × 15827 | 921 of 992 | 1,644,773,376 |

Each bare Zarr v2 directory contains only `.zarray` and present `0/y/x` files. Use uncompressed C-order `|u1`, chunks [Z,128,128], slash separator, zero fill, null compressor and filters. Preserve padding and stored zero chunks. Encode the header as sorted compact JSON with one final LF, as in [verify](replay.py). Check the address inventory and payloads against your authorized source before trusting the result. An unavailable file is insufficient evidence of a sparse zero.

```powershell
$local = python -I -B extension/replay.py --check | ConvertFrom-Json
if ($LASTEXITCODE -ne 0) { throw "Input check failed" }
$local
```

Record these two identities privately after independent verification. Each covers the header first, then present keys in numeric Y,X order. Hash the concatenation of relative name, LF, lowercase file SHA-256 and LF for each entry with SHA-256. The check establishes layout, counts, sizes and local identity. A count alone cannot detect a misplaced chunk. No original input digests are distributed, so the script cannot establish historical identity.

## Run one job at a time

Use the [PowerShell helper and offline provider setup](../USAGE.md) and the [Windows benchmark environment](../REPRODUCE.md#prepare-the-gpu-comparison), including psutil, the thread caps, `temp/cache` and `HECATE_ROWS_PYTHON`. Skip the square inputs and their jobs. Set `HECATE_ROWS_CORES` to one to three available logical CPUs and keep that choice fixed. Use one writer, trusted local paths without links and a fresh output parent. Keep inputs, digests, predictions and logs private.

P uses paired disk-backed sums, S streams rows, and D keeps full sums in RAM. The whole field uses **9.604 µm**, reverse, batch 8, stride 32, evaluated Z [3,19). The strip uses **2.399 µm**, forward, batch 2, stride 128, evaluated Z [23,85). Both use BF16. Check external power and allow 12 GiB each of free disk and GPU memory before every command. The monitor limits sampled worker-tree RSS to 11.5 GiB. Worker timeouts in order are 1000, 900, 900, 360, 360 and 500 seconds.

```powershell
New-Item -ItemType Directory -Path ../field-jobs | Out-Null
Invoke-HecatePython -I -B extension/replay.py --run whole-P --expect $local.whole
Invoke-HecatePython -I -B extension/replay.py --run whole-S --expect $local.whole
Invoke-HecatePython -I -B extension/replay.py --run whole-D --expect $local.whole
Invoke-HecatePython -I -B extension/replay.py --run strip-S --expect $local.strip
Invoke-HecatePython -I -B extension/replay.py --run strip-D --expect $local.strip
Invoke-HecatePython -I -B extension/replay.py --run strip-P --expect $local.strip
```

Each command rechecks the input before starting the published worker. Stop on any failure or power interruption and retain the job directory. The first job per field supplies the reference. Each later `compare.json` must report matching metadata, nonempty decoded PNG and volume outputs, zero changed values, zero outside the evaluated depth and zero file digest differences. Comparison covers the full local strip. It establishes no equivalence to the full PHerc1667 surface. The square-field rechecker does not support these dimensions.

This AI-assisted replay adapter was checked with generated inputs, simulated dispatch and a dry run. The packaged check matched both privately recorded input identities. The exported profiles of all six completed runs passed its layout checks. No model benchmark was repeated with this adapter. Its post-check time includes the layout check. The [original measurements](README.md#worker-measurements) excluded that short step. It invokes the distributed code. It does not certify that code as byte-identical to the earlier measurement build. Credit Giorgio Angelotti and coauthors, Vesuvius Challenge, ESRF Grenoble BM18 and the [catalog contributors](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/metadata.json). Review the [data terms and citation](https://scrollprize.org/data#how-to-cite) and [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) for the public renders and derivatives.
