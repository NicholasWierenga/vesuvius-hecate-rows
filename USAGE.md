# Run Hecate Rows on a local surface

You need a rendered **uint8 Z,Y,X surface volume**, its actual isotropic spacing, and the direction in which the model should see depth. One command produces a 2D probability image and a 3D probability volume. The two predictions use different heads of the same model. The command takes no mesh or raw scroll scan and does no flattening or resampling.

## Check your environment

Extract the archive to a new private directory on a local disk. Start PowerShell in the project root, the directory containing `hecate_rows.py`. Use a dedicated 64-bit CPython 3.12 environment. The scripts use `itertools.batched`, introduced in Python 3.12. All paths below are relative to this directory.

The following PowerShell function stops a command block when Python fails. Define it once in this shell.

```powershell
$ErrorActionPreference = 'Stop'
$PythonExe = (Get-Command python -CommandType Application | Select-Object -First 1).Source
function Invoke-HecatePython {
    & $PythonExe @args
    if ($LASTEXITCODE -ne 0) { throw "Python exited with code $LASTEXITCODE" }
}
Invoke-HecatePython --version
```

The adapter uses NumPy, Zarr-Python 3, numcodecs and PyTorch. The generated tests also need Pillow. For an existing trusted local wheelhouse containing all dependencies for this interpreter, the following is an example setup for the **model-free tests**. Skip the installation command if these packages are already installed. Supply the wheels locally. The [optional Windows recipe](wheels/README.md) lists exact files for a separate CUDA-enabled setup. The measured installation used pre-existing packages.

```powershell
Invoke-HecatePython -m pip install --no-index --find-links ../wheelhouse numpy==2.5.5 zarr==3.5.0 numcodecs==0.18.0 pillow==13.0.0
Invoke-HecatePython -B hecate_rows.py --help
```

You can now run the [generated checks](REPRODUCE.md#generated-checks) without any provider, checkpoint, surface or GPU. For inference, install a PyTorch build for your device and interpreter. The measured GPU environment used Torch 2.9.1+cu128. On a CPU-only host, use a compatible CPU build. Inspect the environment with `Invoke-HecatePython -B -c "import torch; print(torch.__version__, torch.cuda.is_available())"`.

## Estimate resources before downloading weights

The [planner](plan_memory.py) uses only NumPy and Python 3.12. It can work from dimensions alone. Use the actual source chunk height to account for the input cache.

```powershell
Invoke-HecatePython -B plan_memory.py --shape 109 4096 4096 --chunk-y 128 --spacing-um 2.399 --batch-size 2
Invoke-HecatePython -B plan_memory.py --shape 21 3072 3072 --chunk-y 128 --spacing-um 9.596 --batch-size 8 --reverse
```

Alternatively, pass `--input path/to/surface.zarr` or `--input surface.npy` in place of the shape and chunk arguments. This reads only local Zarr v2 or NPY v1/v2 headers. Only give the planner `--array` for a direct child of a Zarr group. For other layouts supply explicit dimensions and chunk height. The planner cannot verify the data or estimate model memory from the header. Use `stream_planned_arrays` for the adapter's `--array-mib` limit after converting bytes to MiB. `paired_cli_logical_scratch` describes the comparison CLI P only. Compare planned arrays against the available host memory *after* reserving space for the model and runtime. The padded output estimate assumes all evaluated plane chunks are stored. Account separately for filesystem overhead, PNG and metadata.

## Install the providers and weights

The published [Hecate release](https://huggingface.co/scrollprize/hecate/tree/9cb86e500e944b11a06a7020403cde5dffb5bcb2) supplies the model, PNG writer and checkpoints. [Proposal 1](https://huggingface.co/scrollprize/hecate/discussions/1) supplies the shared computation. Review the upstream terms and code. Keep the [original MIT notice](https://huggingface.co/scrollprize/hecate/blob/9cb86e500e944b11a06a7020403cde5dffb5bcb2/LICENSE) in `ref/LICENSE`.

**Online setup.** In a fresh copy these optional commands contact Hugging Face. The first installs both provider layouts and the notice. The second downloads both checkpoints, about 1.05 GB in total.

```powershell
Invoke-HecatePython -I -B -S ref/fetch_source.py
Invoke-HecatePython -I -B -S weights/fetch.py
```

**Offline setup.** Skip both fetchers. The checkpoint fetcher contacts the service even when files exist. The source fetcher requires unused destination names. After a partial source installation, start in another clean copy or complete the layout manually. Keep the original bytes, including line endings.

| Local path | Which file to use |
| --- | --- |
| `ref/main/hecate.py` | [Release provider, 9cb86e5](https://huggingface.co/scrollprize/hecate/blob/9cb86e500e944b11a06a7020403cde5dffb5bcb2/hecate.py) |
| `ref/main/hecate_shared_output.py` | [Paired helper, 24a2856](https://huggingface.co/scrollprize/hecate/blob/24a28567c71ef9dd954a3367779c5f8a3481ad78/hecate_shared_output.py) |
| `weights/hecate_2.4um.pth` | Released fine checkpoint for 2.4 µm, at least 64 input planes |
| `weights/hecate_9.6um.pth` | Released coarse checkpoint for 9.6 µm, at least 16 input planes |
| `ref/pr/hecate.py` | [Proposal provider, 24a2856](https://huggingface.co/scrollprize/hecate/blob/24a28567c71ef9dd954a3367779c5f8a3481ad78/hecate.py), benchmark only |
| `ref/pr/hecate_shared_output.py` | Identical copy of the helper in `ref/main/`, benchmark only |

For a single job use the two files under `ref/main/` and the one checkpoint you need. Preserve its original name. The benchmark requires both checkpoints and both provider directories. The adapter checks the provider and checkpoint SHA-256 values in [hecate_rows.py](hecate_rows.py) and uses the release's strict weights-only loader. A valid digest identifies the expected file. Use a trusted directory with no concurrent changes.

## Check the input first

The tests used regular uncompressed Zarr v2 arrays. Edge chunks can cover fewer logical pixels while retaining their full padded size on disk. Experimental variable-size chunk grids are outside the tested contract. If the planner cannot read a header, use the actual shape and storage chunk height. Use the measured pitch. Values at the exact two-percent tolerance boundary can fail the floating-point check.

The folder containing the two completed outputs opens directly in [Depth Desk](profiles/DESK.md). Use its documented `python -B` command. In particular, Python isolated mode suppresses imports of the viewer's sibling modules.

A valid array header does not prove that every stored object was copied. A missing Zarr chunk can look just like an intentional all-zero region, and the model skips blank windows. Use a verified complete, immutable copy and an inventory from the publisher or your own trusted source. The reference study includes a [separate input verifier](inputs/verify_inputs.py) for its exact preparation recipe. It is specific to those two fields.

## Run one job

For a CPU check, place a small authorized `surface.npy` in the project root. This example assumes 9.6 µm spacing on all three axes and forward depth order. CPU defaults are FP32, batch one and half-patch stride. Large CPU jobs can take a long time.

```powershell
Invoke-HecatePython -B hecate_rows.py --input surface.npy --provider ref/main --checkpoint weights/hecate_9.6um.pth --spacing-um 9.6 --out result
```

Choose a **new directory name** for every output. Its parent must exist. The names in these examples create siblings of the project files, leaving the benchmark's `runs/` directory available. Use one writer. Keep outputs outside input arrays and all geometry, predictions and logs private.

| Option | Meaning |
| --- | --- |
| `--input` | A local uint8 ZYX `.npy` file, Zarr array or Zarr group. Preserve unnormalized intensities. |
| `--array` | Member of a group, default `0`. Ignored for a bare array. |
| `--spacing-um` | Use an actual isotropic spacing strictly inside the 2% tolerance of the model pitch. Exact endpoints can fail the floating-point comparison. Check the axes independently. A single number cannot establish isotropy. |
| `--reverse` | Reverse depth before the central crop. The final Zarr stays in original plane order. An odd number of spare planes shifts the selected interval by one. |
| `--stride` | Overlap step in XY pixels. Defaults to 128 for fine or 32 for coarse. Allowed range is 1 through the patch side, 256 or 64 respectively. |
| `--batch-size` | Positive number of scheduled patches per batch. Use the same size on both sides of a numerical comparison. |
| `--device`, `--precision` | Select `cpu` or `cuda` and `fp32` or `bf16`. BF16 requires compatible CUDA hardware. |

The next examples use both [prepared arrays](inputs/PREPARE.md) in the same checkout. The coarse render was pooled in depth as well as downsampled in XY. Selecting its XY pyramid level alone gives the wrong Z spacing. The directions are specific to this execution check.

```powershell
Invoke-HecatePython -B hecate_rows.py --input inputs/fine.zarr --provider ref/main --checkpoint weights/hecate_2.4um.pth --spacing-um 2.399 --batch-size 2 --device cuda --precision bf16 --out fine-result
Invoke-HecatePython -B hecate_rows.py --input inputs/coarse.zarr --provider ref/main --checkpoint weights/hecate_9.6um.pth --spacing-um 9.596 --reverse --batch-size 8 --device cuda --precision bf16 --out coarse-result
```

## Read and verify the result

Check that Python exited successfully and the destination has all three products.

- `image.png` is the learned 2D probability map. `image.json` records the checkpoint, spacing, direction, precision and stride.
- `volume.zarr` is a single-resolution v2 array with the original Z,Y,X shape. Read `evaluated_z_interval` as a half-open range of original plane indices. Outside it, and in unsupported columns, values are zero. Omitted chunks decode as zero. Each uint8 probability represents a rounded value on the 0–255 scale.
- The terminal JSON includes `total` and `active` patch counts. Subtract to find skipped patches. `calls` counts nonempty batches. `chunk_files` and `encoded_bytes` count emitted 3D payload files and compressed bytes. A successful run alone cannot establish orientation, ink quality or depth accuracy.

## Capacity and recovery

The adapter keeps at most one model patch height of float sums and a stripe of up to 256 output rows. Memory also depends on width, model depth, batch size and source chunk height. Single full-height input chunks can require buffering the entire selected depth. The once-per-key input check covers regular local unsharded Zarr arrays in the tested configuration.

`--array-mib` defaults to 4096 MiB. It checks the estimated major host arrays before loading the model. Allow additional space for Torch, device workspaces, decoder buffers, codecs, Python, mapped files and OS caches. The standalone command has no free-space, power or GPU guard and imposes no thread limit. Budget for the full output. Smaller batches can help when device memory is tight.

The adapter builds a temporary sibling directory and renames the completed bundle into place. It has no resume or concurrent-writer protection. After a forced stop, a partial directory may remain. Retain the diagnostic output and use a new name for the next run. Never use an incomplete bundle as a reference.
