# Resume a paired Hecate Rows export

Save the first 256 rows of a map and depth volume, let Python exit, then finish in a new process. **The example invents the surface and both scores.** It runs offline on CPU without a model, provider, checkpoint or scan.

Start at the checkout root containing `hecate_rows.py`, `stream_core.py` and `resume/`. Use 64-bit CPython 3.12 with the [demo packages](../requirements-demo.txt) and their dependencies installed. Choose an unused folder under an existing writable private local directory. Use one writer and avoid links, junctions, network paths and `..`. If `rows-demo` already exists, change the name in both commands.

## 1. Save the first strip

```sh
python -B -m resume.example begin rows-demo
```

Let the command stop on its own. It reopens the committed strip and checks that no finished pair exists. Continue only after exit 0 and a JSON line matching `rows-demo/BEGIN.json`, including `"committed_rows":256` and `"pair_verified":false`.

## 2. Finish the remaining 91 rows

Use the same checkout and environment. Leave the folder untouched, including the lock files. Keep logs elsewhere.

```sh
python -B -m resume.example finish rows-demo
```

The new process checks the saved strip and receipt, then completes the pair. It reopens `image.png`, `image.json` and `volume.zarr`, checks the metadata and compares the map and volume with the journal. Require exit 0 and a JSON line matching `rows-demo/FINISH.json` with `"resumed_from":256`, `"committed_rows":347` and `"pair_verified":true`.

At the first resumed pixel, X 0 and Y 256, expect map byte **118** and volume bytes **75, 0, 114** at native Z 1, 5, 16. An overlapping batch keeps its original members. Dropping the earlier patch would change 118 to 111.

Keep `rows-demo/generated-pair/` with both receipts. The ordinary sidecars name a checkpoint for layout compatibility. Depth Desk can label these invented scores “Local bundle”. If either command fails, keep the folder private and treat any output as unverified. This planned stop offers no power-loss protection.

Run `python -B -m unittest resume.test_example` for generated checks against uninterrupted Rows. See [Methods and limits](METHODS.md) for the separate experimental CPU FP32 command on a prepared render. Preserve the upstream notices. The [MIT license](LICENSE) covers original project material. Codex AI agents contributed code and documentation.
