# Recreate the fourteen requests

From the project root, choose **one** command below. Use Python 3.12 with
[NumPy](../requirements-demo.txt). Replace the destination with a **new**
directory under an existing private, unsynced parent outside the checkout.
Omit `--plan` for just the two box lists using the Python standard library.

**Windows PowerShell**

```powershell
python -I -B roi/cases.py ..\roi-requests --plan
```

**Linux**

```sh
python3.12 -I -B roi/cases.py ../roi-requests --plan
```

[The generator](cases.py) writes UTF-8 JSON directly. Windows PowerShell
5.1 can write UTF-16LE with `>`, so use the saved files instead of redirecting
the summary. Keep each `boxes-*.json` with its matching `plan-*.json` when
copying the directory. An existing destination is refused.

```text
boxes-whole.json   7 boxes   plan-whole.json   40 batches   314 of 18810 slots
boxes-strip.json   7 boxes   plan-strip.json   22 batches   43 of 861 slots
```

Each list goes straight to `--boxes` in [the regional command](README.md).
Its entries are A through G in [formula order](RESULTS.md), each a local
`[x0, y0, x1, y1]` with exclusive upper bounds. For a quick check, add
(80, 64) to A's origin or (8, 48) to B's. Both give (2560, 1792) on
the 9B field and (7936, 512) on the 1667 band. **Add 19,200 to the band Y**
to locate that point at Y 19,712 on the level 0 surface. Planning always
uses the local band grid.

## Check the plan

`--plan` calls [paired_regions.py](paired_regions.py) in **plan** mode twice.
It checks the following counts and scored intervals before saving the files.
These are nominal patch slots before blank filtering. Direct patches overlap
at least one box. Companions belong to the same original batches.

| Preset | Scored Z | Batches selected / parent | Direct + companions | Slots selected / parent |
| --- | --- | ---: | ---: | ---: |
| whole · 9B | [3, 19) | 40 / 2,352 | 141 + 173 | 314 / 18,810 |
| strip · 1667 | [23, 85) | 22 / 431 | 33 + 10 | 43 / 861 |

To inspect one plan directly, run either line with the same interpreter.
Both record the CUDA BF16 settings of the experiment. Planning uses the CPU
and opens no scan, provider or checkpoint.

```sh
python -I -B roi/paired_regions.py plan --shape 21 3671 5308 --spacing-um 9.604 --reverse --stride 32 --batch-size 8 --cache-mib 128 --array-mib 2048 --array 0 --device cuda --precision bf16 --boxes ../roi-requests/boxes-whole.json
python -I -B roi/paired_regions.py plan --shape 109 1024 15827 --spacing-um 2.399 --stride 128 --batch-size 2 --cache-mib 128 --array-mib 2048 --array 0 --device cuda --precision bf16 --boxes ../roi-requests/boxes-strip.json
```

The `launch_sha256` value lets a later `--expect-plan` check catch changes
to the selected settings, ordered boxes, code and pins. These presets omit
`--source-note`. A same-shaped substitute can pass this check. Verify the
[prepared input](../extension/REPLAY.md#prepare-local-inputs) independently,
including its inventory, sampling, direction and XY mapping. If using a private
source note, make a fresh plan with that note and supply it again at launch.
The note records your claim. The planner cannot verify it or check the input
layout. Actual model calls, peak process memory and agreement with a reference
require separate measurements.
