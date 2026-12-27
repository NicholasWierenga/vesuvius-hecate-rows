# Ask for several regions on one Hecate grid

Choose rectangles in a local surface render. Receive one map and one full-depth volume **per request**. The command keeps the parent patch grid, evaluates a shared batch once and records where each cut belongs. Use this when you need both outputs for a few small areas and have the source render but no predictions.

**Already have the full outputs?** [Read points directly](../profiles/README.md) or open [Depth Desk](../profiles/DESK.md). Both avoid inference. For a large fraction of the image, the [row writer](../USAGE.md) can be cheaper because it releases finished rows.

[Model-free exercise](EXAMPLE.md) · [Recreate the two plans](CASES.md) · [Real comparisons](RESULTS.md) · [Input cache](TILES.md) · [Transfer a point](LOCATIONS.md)

## Try it without a model

Run these from a trusted checkout in a private directory with 64-bit Python 3.12 and the [four demo packages](../requirements-demo.txt). Use a new output name. The example draws a simulated pattern, scores it twice and checks the saved bytes. It never opens a checkpoint.

```sh
python -I -B roi/example.py rosettes
python -B profiles/depth_desk.py --regions rosettes --open
```

In the first map, set **Render Z** to 3 at the center. Choose the second region in **Matches**. Parent X 432, Y 240 stays fixed. Local X 160, Y 160 becomes X 32, Y 128. In either view the map byte is 204 and the selected depth byte is 51. A local address copied unchanged would move you to a different pixel. Stop the viewer with Ctrl+C.

## Plan first

The planner needs Python and NumPy. It reads no source arrays or weights. Give the **entire prepared parent** in Z, Y, X order. Each rectangle is zero-based `x0 y0 x1 y1`, with exclusive upper bounds. Repeat `--box` or provide one JSON list of four-integer lists via `--boxes`. Keep request order. Repeats and overlaps each get their own output.

```sh
python -I -B roi/paired_regions.py plan --shape 109 1024 15827 --spacing-um 2.399 --batch-size 2 --stride 128 --device cuda --precision bf16 --cache-mib 128 --box 7856 448 8016 576 --box 7928 464 8088 592
```

This example selects 7 batches and 14 slots, including 12 contributors and 2 companions. It uses the [prepared 1667 band](../extension/REPLAY.md#prepare-local-inputs) as the parent. It is 1,024 rows high. Its Y 512 means row 19,712 of the level-0 surface. Running the entire surface can produce another patch grid. Do not extrapolate equality to that larger parent.

`touched_groups` counts nominal batches with at least one contributing patch. Other members of each such batch count as `companion_patches`. The planner cannot tell which inputs will be blank. Inference keeps active companions in the same order whenever a batch contributes active scores. Blank patches still contribute blend weights. Export preserves increasing native input Z, including zero-filled unevaluated planes.

## Run the two tested request lists

1. Follow the [provider and checkpoint setup](../USAGE.md) for the pinned release and paired helper under `ref/main`. You need the PyTorch runtime and the matching checkpoint. Obtain your own permitted source and [prepare and verify it](../extension/REPLAY.md#prepare-local-inputs). Use a stationary local uint8 ZYX NPY array, Zarr array or Zarr group. Independently verify dimensions, depth order, every present file and every intended sparse gap. Missing data can look like blank input.
2. [Generate the lists and saved plans](CASES.md) using `python -I -B roi/cases.py ../roi-requests --plan` in this exact checkout. Keep the parent of your checkout private. These two presets expect the following filenames and CUDA BF16. Select the command for the field you prepared. Use a new output directory name and one writer.

```sh
python -I -B roi/paired_regions.py run --input ../field-inputs/coarse.zarr --provider ref/main --checkpoint weights/hecate_9.6um.pth --spacing-um 9.604 --reverse --stride 32 --batch-size 8 --cache-mib 128 --array-mib 2048 --array 0 --device cuda --precision bf16 --boxes ../roi-requests/boxes-whole.json --expect-plan ../roi-requests/plan-whole.json --out ../coarse-regions
python -I -B roi/paired_regions.py run --input ../field-inputs/fine.zarr --provider ref/main --checkpoint weights/hecate_2.4um.pth --spacing-um 2.399 --stride 128 --batch-size 2 --cache-mib 128 --array-mib 2048 --array 0 --device cuda --precision bf16 --boxes ../roi-requests/boxes-strip.json --expect-plan ../roi-requests/plan-strip.json --out ../band-regions
```

3. Check exit status, reported counts and the completed directory. Each `region-0001`, `region-0002` and subsequent folder contains `image.png`, `image.json` and `volume.zarr`. Keep `index.json`, the boxes, plan and verified source mapping with them. See [how to open a region set](../profiles/DESK.md#open-a-region-set). Pass an absolute path without parent-directory segments to the viewer when using outputs outside the checkout.

For CPU work choose `--device cpu --precision fp32` in **both** a new plan and the run. For other fields use their own pitch, direction, stride, checkpoint and batch size throughout. Use a new saved plan after changing the source, settings or code. CPU, GPU and different batch configurations can give different quantized scores.

## What the optional guard checks

`--expect-plan` compares the saved `launch_sha256` with a new digest of effective settings, parent shape, ordered boxes, code bytes, expected provider and checkpoint pins, and an optional source claim. The provider and input are opened before this comparison. Use only trusted files. A successful guarded run stages `launch.json` alongside the exports. A run without this option does not write a launch record.

The digest excludes the printed diagnostic counts and input pixels. A different input with the same shape can pass. Edited or substituted documents are possible. Keep the actual input inventory and trusted plan separately. To record your own identity claim, give the same private `--source-note FILE` to plan and run and use `--expect-plan`. The JSON object needs exactly two fields.

| Field | Value |
| --- | --- |
| `inventory_sha256` | 64 lowercase hexadecimal characters identifying your independently verified inventory |
| `origin_xy` | Two nonnegative integer offsets for a translation, e.g. `[0,19200]` on the band, or `null` if no simple translation applies |

The note documents your check. The program cannot authenticate that claim or infer scales and directions. Use a separate record for any additional transformations.

## Cost, recovery and limits

- `--cache-mib` limits retained selected tiles. Evicted tiles can be requested again. Logical chunk touches can differ from physical reads. See the [reader contract](TILES.md).
- `--array-mib` limits the sum of the major planned arrays. The default is 2,048 MiB. Budget separately for Python, the model, GPU, temporary arrays, codecs, backend caches and disk. All requested accumulators and result arrays can coexist.
- Region sets for Depth Desk must fit its [size and count limits](../profiles/DESK.md#open-a-region-set). The inference command can produce more regions than the set viewer accepts. Individual bundles remain readable.
- The command stages a fresh sibling directory and renames it at completion. It supplies no lock, resume or crash recovery. Never use a pending directory as a result. Keep inputs, maps, coordinates, statements of source identity and logs private. No checkpoint, scan or prediction is supplied.
- The [evidence](RESULTS.md) measures faithful exports on two local grids. It does not validate ink, reading order, or a speed advantage over existing regional implementations. See [credits](../extension/README.md#scope-and-credits) and [prior art](../prior.md).

For generated checks run `python -B -m unittest discover -s roi -p "test_*.py"` and `python -B -m unittest discover -s profiles -p "test_*.py"` from the project root. Tests use the checkout as a command-line project. The sibling modules are not an installed Python package.
