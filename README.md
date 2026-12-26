# Hecate Rows

Create a **2D probability PNG and a full-depth 3D Zarr** from one local surface render. The adapter uses [darthceltic85’s paired Hecate proposal](https://huggingface.co/scrollprize/hecate/discussions/1) and finishes rows once later patches can no longer affect them. It writes final chunks without creating image-sized temporary blending files.

On two fields of one public PHerc0139 surface, **every output file matched the paired proposal**. The proposed paired CLI used 4,240 MiB and 657 MiB of temporary storage respectively. The streamed adapter needed no blend files. An optimized dense RAM control also used no blend files, at higher host memory cost. See [all recorded results and limitations](RESULTS.md) and [the trial ledger](measurements.csv). Two of three planned rotations were completed, with a restart between the two coarse trials. No general speed advantage is claimed.

![First paired comparison. Fine peak host memory was 2,139 MiB for Rows versus 5,982 MiB for the full RAM control. Both avoided temporary blend files. GPU memory reservations were identical.](figures/paired-resources.png)

Use the [memory planner](USAGE.md#estimate-resources-before-downloading-weights) to estimate host buffers and output sizes before retrieving checkpoints. For a 2D-only streaming runner with remote input and row restart, see [inksurf](https://github.com/SuperOptimizer/nwc/blob/06613a94d8f9bff7632eee5781fc007250df2205/examples/inksurf.c#L1-L23). This adapter targets the original pair of outputs with their original numeric encoding. It has no remote-input or restart feature.

| Goal | Start here |
| --- | --- |
| Run the real provider on invented input | [Linux CPU walkthrough](linux/README.md) |
| Try the row writer offline | [Four-case worked example](example/README.md) |
| Inspect the map, profile and two sections together | [Depth Desk](profiles/DESK.md) · `python -B profiles/depth_desk.py --demo --open` |
| Query a completed pair at selected pixels | [Native depth profiles](profiles/README.md) |
| Check the installation without a model or scan | [Environment setup](USAGE.md#check-your-environment), then [generated CPU checks](REPRODUCE.md#generated-checks) |
| Run your own surface on CPU or CUDA | [Install the two provider files and one checkpoint](USAGE.md#install-the-providers-and-weights), then [run a job](USAGE.md#run-one-job) |
| Compare storage, parity and time on Windows | [GPU comparison](REPRODUCE.md#prepare-the-gpu-comparison) and [measurement notes](NOTES.md) |

## Try it without a model

From a new Python 3.12 environment in the project root, run the four-case example. It uses invented input and writes into a new local folder. The last command plans a 4,096 × 4,096 field without allocating the volume.

```sh
python -m pip install -r requirements-demo.txt
python -I -B example/paired_example.py . worked
python -B plan_memory.py --shape 109 4096 4096 --chunk-y 128 --spacing-um 2.399 --batch-size 2
```

The example should print four passes. A separate [CPU and CUDA setup](USAGE.md) covers the real model. No model, checkpoint or surface is fetched by the example.

## Inspect both predictions locally

[Depth Desk](profiles/DESK.md) opens the completed folder directly. Choose an exact map pixel to see the depth scores at the same location, with uncomputed planes marked separately. The preview uses invented data. These are distinct model outputs and a zero value alone cannot establish what is in the source.

![Generated Depth Desk preview with aligned map and depth views.](figures/depth-desk.png)

## What to supply

Start in the project directory containing `hecate_rows.py` with 64-bit CPython 3.12. Supply an already rendered, unnormalized uint8 Z,Y,X array, the actual isotropic spacing and the correct depth direction. The fine checkpoint takes at least 64 planes near 2.4 µm. The coarse checkpoint takes at least 16 near 9.6 µm. The adapter accepts local Zarr or NPY and performs no flattening or resampling.

For example, after setup, a forward 9.6 µm CPU job in PowerShell is

```powershell
python -B hecate_rows.py --provider ref/main --input surface.npy --checkpoint weights/hecate_9.6um.pth --spacing-um 9.6 --out result
if ($LASTEXITCODE -ne 0) { throw 'Hecate job failed' }
```

Use a new output directory with an existing parent. The command creates `result/image.png`, `result/image.json` and `result/volume.zarr`. The two heads are distinct. The 3D array preserves input plane order and has zeros outside its half-open `evaluated_z_interval`. Keep all data and derived predictions private.

## Storage and evidence

The [paired proposal](https://huggingface.co/scrollprize/hecate/discussions/1) already shares a feature pass. Its temporary float32 arrays and preliminary 2D image occupy 265 bytes per XY site for the fine model and 73 for the coarse model. Hecate Rows keeps a patch height of sums and up to 256 rows of output bytes. For a fine field 4,096 columns wide and at least 256 rows tall, those two buffers total 319 MiB. This excludes the source cache, model, batch, codecs, and final files. The [working limits](USAGE.md#capacity-and-recovery) explain when the input layout matters.

The [small reference comparisons](NOTES.md) cover two fields from one surface and synthetic edge cases. They test faithful execution. They do not assess ink quality. Compare against [other implementations](prior.md), including a dense RAM control and an alternative contiguous band, before interpreting the resource measurements. The [reproduction procedure](REPRODUCE.md) separates generated tests, GPU checks and optional timing runs.

The provider source, checkpoints, geometry and predictions are acquired separately. Preserve the upstream [MIT notice](https://huggingface.co/scrollprize/hecate/blob/9cb86e500e944b11a06a7020403cde5dffb5bcb2/LICENSE). The [benchmark inputs](inputs.md) were cropped from one public surface and pooled in depth for the coarse case. Credit Giorgio Angelotti and coauthors, [Vesuvius Challenge](https://scrollprize.org/data#how-to-cite) and ESRF Grenoble. The reference surface is available under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The published measurements describe computer resource use and agreement on fields selected by geometry. No locations were chosen to exhibit writing. Codex AI agents developed this adapter and its tests. No upstream endorsement is implied.

## Authorship and external dependencies

The original adapter implements the strip reader, ordered accumulation, output scheduling, sparse file writer and measurement tools. It follows the patch, Hann weighting, support and file metadata contracts of the released Hecate provider and the shared-output proposal. A few short literal metadata values and the established CLI names must match those contracts. The provider supplies the neural network, strict checkpoint loader and PNG encoder. Proposal 1 supplies the shared projection implementation. These components are installed separately and retain their own terms and credits. We make no ownership claim to the provider, paired helper, weights or data. The [MIT license](LICENSE) applies to this project’s original code, documentation and generated fixtures. It grants no rights to provider files, weights, scans or third-party material. See the [input attribution and methods](inputs.md) before using any external data.
