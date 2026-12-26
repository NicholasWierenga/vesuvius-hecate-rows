# Try the Hecate Rows callback without a model

[paired_example.py](paired_example.py) generates one small Zarr array and writes a grayscale PNG, an image sidecar and a full-depth Zarr array for each direction and patch size. The values are invented. No provider, weights, Torch, GPU, scan or download is needed.

## Run it

Start PowerShell in the project root with 64-bit CPython 3.12, NumPy, Pillow, Zarr-Python 3 and numcodecs installed. Supply a fresh output directory name. The example keeps the files for inspection. If interrupted, use a new name on the next run.

```powershell
$rows = '.'
$out = '.\worked'
python -I -B example/paired_example.py $rows $out
if ($LASTEXITCODE -ne 0) { throw 'Example failed' }

foreach ($case in 'coarse-forward','coarse-reverse','fine-forward','fine-reverse') {
    python -I -B "$rows/bench/compare.py" "$out/$case/expected" "$out/$case/rows"
    if ($LASTEXITCODE -ne 0) { throw "Comparison failed for $case" }
}
```

The script prints four `PASS` lines only after it reopens each PNG and Zarr and checks every decoded byte against arrays calculated directly from the invented input. It writes `verified.json` after all four pass. The four separate comparator runs each print a JSON record. Look for `ok: true`, two nonempty arrays on both sides, zero changed values and zero nonzero values outside the evaluated interval. File digests are reported separately. Compression and serialization can change with library versions.

## Follow one pixel

The input is a 67 × 259 × 261 uint8 ZYX array with a disc, a single-depth dot, two points outside the central crop, and a 3 × 5 rectangle at the lower right. That rectangle is the entire valid area of the last spatial output chunk. Batch size three leaves one final scheduled patch at each scale. The same artificial array exercises the two plan sizes. Nominal spacings only select the plan.

In `stream()`, the callback receives the active YX origins and a borrowed uint8 batch in model depth order. Its two signals use the first oriented plane and the current model plane index, respectively. A column with any input signal in the crop gets a PNG byte of `255 - first` and a volume byte of `input + index`. Empty columns get zero. Values fit in uint8 by construction. The callback divides by 255 and multiplies both arrays by the supplied positive window, returning float32 BYX and BZYX. It returns all depth planes, including the two fine margins. It never retains the borrowed buffer.

`run_rows` trims the margins, restores original Z order and calls `Sink.put` synchronously. Iterating to exhaustion finishes the final chunk writes. For this small example Pillow saves the collected 2D rows. The reference computes the two byte arrays in original coordinates without a patch loop and writes the volume through ordinary Zarr assignment. Each patch covering a given site predicts the same unweighted value, so the answer follows directly from the input.

Check the PNG at `[258, 260]` and the volume at `[32, 258, 260]`. The latter input byte is 71. Reversal changes the model plane index at this fixed input position.

| Case | Evaluated original Z | PNG byte | Volume byte | Active / scheduled patches | Stored / logical chunks |
| --- | --- | ---: | ---: | ---: | ---: |
| Coarse forward | [25, 41) | 154 | 78 | 26 / 64 | 32 / 268 |
| Coarse reverse | [26, 42) | 188 | 80 | 26 / 64 | 32 / 268 |
| Fine forward | [2, 64) | 224 | 102 | 4 / 4 | 124 / 268 |
| Fine reverse | [3, 65) | 239 | 104 | 4 / 4 | 124 / 268 |

## What the check establishes

On Windows with CPython 3.12.16 and the versions in the [environment guide](../USAGE.md), all four cases agreed with direct calculation at every one of 270,396 PNG pixels and 18,116,532 Zarr positions. The two sets of 328 files also matched byte for byte. Unused depths and padding were zero. The generated results stay on your machine.

The example uses the real strip accumulator and Zarr sink. Both paths share the metadata helper, Pillow and the Blosc codec. This checks integration and byte preservation using invented values. It does not test Hecate's neural network or its own PNG encoder. The synthetic sidecar explicitly identifies a fixture. The [profile example](../profiles/README.md) uses its own independent test bundle with the native naming convention.
