# Restarting a local paired export

**Experimental, single-threaded CPU FP32 only.** The [generated exercise](README.md) demonstrates a planned process stop. It does not establish compatibility with real model weights, arbitrary crashes or Windows input handling.

## Prepare an optional model run

Run from the [Hecate Rows a3a4d9b8 root](https://github.com/NicholasWierenga/vesuvius-hecate-rows/tree/a3a4d9b8f978fdf286d1f831b1c08d5578fbc0f4) with the complete `resume/` directory beside `hecate_rows.py` and `stream_core.py`. Use 64-bit CPython 3.12, the [demo packages](../requirements-demo.txt), their dependencies and compatible CPU PyTorch.

Follow the [offline setup](https://github.com/NicholasWierenga/vesuvius-hecate-rows/blob/a3a4d9b8f978fdf286d1f831b1c08d5578fbc0f4/USAGE.md#install-the-providers-and-weights). Supply `ref/main/hecate.py` from release `9cb86e5`, `ref/main/hecate_shared_output.py` from proposal `24a2856`, `ref/LICENSE` and one matching checkpoint. The command checks SHA-256 for both scripts and the checkpoint.

Use a stationary, single-link, local `.npy` surface render with unnormalized uint8 values in Z,Y,X order. This example assumes forward depth, isotropic 9.6 µm sampling and at least 16 planes. Use the actual spacing. For fine sampling near 2.4 µm, select `hecate_2.4um.pth` and supply at least 64 planes. Add `--reverse` only when the model needs reversed depth. Zarr input is unsupported.

```sh
python -B -m resume.command --provider ref/main --input surface.npy --checkpoint weights/hecate_9.6um.pth --spacing-um 9.6 --device cpu --precision fp32 --work saved-rows --out result
```

To verify the intended source, append `--input-sha256` and an independently trusted 64-digit hex digest of the entire NPY. Without it the job binds the bytes first observed. Windows path and file-handle timestamps may disagree and cause a refusal. Keep the checks enabled.

Choose separate unused names under existing private local parents. Use one writer and avoid links. Allow space for journal rows, compressed tiles, the final copy and abandoned stages. The default 4,096 MiB limit covers planned arrays only.

## When to resume

After an ordinary interruption, confirm the writer has exited, the output is absent and the inputs stayed unchanged. Repeat the identical command on the same machine and installation. Leave pending directories and lock files intact. There is no automatic restart.

The journal records complete 256-row strips and a final remainder. Jobs of 256 rows or fewer have no intermediate checkpoint. Restart verifies each strip and preserves overlapping batches, so some predictions may repeat. Even a restart with all strips committed loads the model once and scans the entire input twice.

The command checks the input, provider, checkpoint, code, plan and runtime identity. Direct `engine.export` callers supply their own safeguards. **Retire the workspace after a failed final identity check**, even if the input is restored or the marker could not be written. Never remove `IDENTITY-CHANGED`. Changed inputs or settings need a fresh job. These checks cannot exclude transient edits, coordinated rollback or power loss.

## Accept and inspect the pair

Require exit zero, a final JSON report with `stop` and `finalize.rows` equal to the render height, and `image.png`, `image.json` and `volume.zarr` together in `result/`. The writer verifies decoded PNG rows, stored volume frames, inventory and metadata against the completed journal before renaming the bundle. If the process ends without confirmed success, keep any destination separate and unverified.

**Optional independent comparison.** If you already have an authorized, trusted uninterrupted reference from the same calculation, use the full checkout. Allow memory for both decoded maps.

```sh
python -I -B bench/compare.py reference result
```

Require exit zero and `ok: true` for matching metadata and decoded scores. Also require `volume.one_absent_chunks` to be zero for matching sparse keys. For exact encoded file agreement check `file_digest_mismatches` is zero. This comparison does not validate the model’s predictions.

Open a completed pair with `python -B profiles/depth_desk.py result` in the full checkout. Visit the printed private loopback address. Stop with Ctrl+C. The map and volume are separate scores. Depth follows the input order, and planes outside `evaluated_z_interval` are unscored. “Local bundle” does not prove inference. Keep generated pairs with their synthetic receipts. Keep renders, digests, journals, logs and outputs private.

## Credits

Hecate Rows contributors developed this extension with Codex AI assistance. The [MIT license](LICENSE) covers original project material. Preserve the notices for the [Vesuvius Challenge Hecate release](https://huggingface.co/scrollprize/hecate) and [darthceltic85’s paired-output proposal](https://huggingface.co/scrollprize/hecate/discussions/1). Weights and input data retain their own terms.
