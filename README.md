# Hecate Rows

Create a **2D probability PNG and a full-depth 3D Zarr** from one local surface render. The adapter uses [darthceltic85’s paired Hecate proposal](https://huggingface.co/scrollprize/hecate/discussions/1) and finishes rows once later patches can no longer affect them. It writes final chunks without creating image-sized temporary blending files.

**Both original exports matched the paired proposal across four real fields from three surfaces.** The tests cover two [PHerc. 139 crops](RESULTS.md), a [complete coarse PHerc. 9B field and a full-width fine PHerc. 1667 band](extension/README.md). The latter is a strip of a larger render. The checks cover every decoded value, file digest and metadata document. They assess faithful execution. They do not identify ink.

[At native resolution](native/RESULTS.md), Rows exported both files for the entire 21,231 × 14,682 PHerc. 9B T2 field. Its worker peaked at **3.704 GiB of host memory**. Both outputs matched the released two-pass Hecate program on three full-width strips covering **9.33%** of the field. The remaining rows have no comparison against that program. An [alternative buffer](native/RESULTS.md#a-simpler-way-to-keep-the-same-blend) matched every exported byte value across the entire field using the same prediction code. The completed runs used separate local supervision. A [Windows launcher trial](native/RESULTS.md#what-the-public-commands-reproduce) stopped before completion.

On the fine PHerc. 139 crop, the paired proposal used **4,240 MiB** of temporary blend files. Both Rows and the dense RAM control avoided these files. Rows used **2,139 MiB** of peak sampled process-tree memory against **5,982 MiB** for dense RAM in the first comparison. The dense control finished sooner in both additional fields. On both additional fields, a [simpler overlap control](extension/README.md#additional-overlap-control) also matched every file. It finished sooner and used more host memory than Rows. There is no general speed claim. [Original measurements](measurements.csv) · [Additional measurements](extension/resources.csv)

![First paired comparison. Fine peak host memory was 2,139 MiB for Rows versus 5,982 MiB for the full RAM control. Both avoided temporary blend files. GPU memory reservations were identical.](figures/paired-resources.png)

Use the [memory planner](USAGE.md#estimate-resources-before-downloading-weights) to estimate host buffers and output sizes before retrieving checkpoints. For a 2D-only streaming runner with remote input and row restart, see [inksurf](https://github.com/SuperOptimizer/nwc/blob/06613a94d8f9bff7632eee5781fc007250df2205/examples/inksurf.c#L1-L23). This adapter targets the original pair of outputs with their original numeric encoding. It has no remote-input or restart feature.

| Goal | Start here |
| --- | --- |
| Generate a few map and volume pairs on the original patch grid | [Regional command](roi/README.md) · [Fourteen real comparisons](roi/RESULTS.md) |
| Estimate and check viewer memory | [Opening and zoom](profiles/LARGE.md) · [Verify a copied pair](COPY.md) |
| Follow the same pixel across overlapping maps | [Three generated regions](roi/EXAMPLE.md) · [Region picker](profiles/DESK.md#open-a-region-set) · [Why coordinates matter](roi/LOCATIONS.md) |
| Check the native PHerc. 9B result and plan an export | [Native export and official CLI check on 9.33% of the field](native/RESULTS.md) · [Dry plans and Windows launch](native/README.md) · [Verify the native input](native/SOURCE.md) · [Compare three bands](native/CORES.md) |
| Check a memory-saving change to simple carry | [Copy rows one plane at a time](design/CARRY2.md) · [Compare full-field measurements](native/RESULTS.md#a-simpler-way-to-keep-the-same-blend) |
| Compare the buffer choices on generated data | [Two measured CPU workloads](design/BANDS.md) · [Try the three-way carry check](design/CARRY_STREAM.md) |
| Compare a different way to buffer both outputs | [Try the optional Frontier CPU reducer](design/FRONTIER.md). Check the shape and callback rules first. |
| Check memory on Windows | [Opt-in process and Job counters](native/HOST-PEAKS.md) · [Try a generated allocation](native/HOST-PEAKS.md#try-the-counters-without-a-model) |
| Split a job while preserving patch partners | [Plan the inputs at a specified scratch limit](native/SPLIT.md) · [Catch a misplaced score on generated data](native/COMPARE.md) |
| Check the complete field and the wide band | [Results](extension/README.md) · [Run the comparison](extension/REPLAY.md) |
| Run the real provider on invented input | [Linux CPU walkthrough](linux/README.md) |
| Try the row writer offline | [Four-case worked example](example/README.md) |
| Inspect the map, profile and two sections together | [Depth Desk](profiles/DESK.md) · `python -B profiles/depth_desk.py --demo --open` |
| Query a completed pair at selected pixels | [Native depth profiles](profiles/README.md) |
| Check the installation without a model or scan | [Environment setup](USAGE.md#check-your-environment), then [generated CPU checks](REPRODUCE.md#generated-checks) |
| Run your own surface on CPU or CUDA | [Install the two provider files and one checkpoint](USAGE.md#install-the-providers-and-weights), then [run a job](USAGE.md#run-one-job) |
| Compare storage, parity and time on Windows | [GPU comparison](REPRODUCE.md#prepare-the-gpu-comparison) and [measurement notes](NOTES.md) |

## Try it without a model

Already have NumPy? From the checkout root, `python -I -B design/check_io.py` exercises the row and tile outputs of the streaming reducer on generated arrays. It needs no model, source scan or image writer.

From a new Python 3.12 environment in the project root, run the four-case example. It uses invented input and writes into a new local folder. The last command plans a 4,096 × 4,096 field without allocating the volume.

```sh
python -m pip install -r requirements-demo.txt
python -I -B example/paired_example.py . worked
python -B plan_memory.py --shape 109 4096 4096 --chunk-y 128 --spacing-um 2.399 --batch-size 2
```

The example should print four passes. A separate [CPU and CUDA setup](USAGE.md) covers the real model. No model, checkpoint or surface is fetched by the example.

## Inspect both predictions locally

[Depth Desk](profiles/DESK.md) opens a completed Hecate prediction folder directly. The four-case `worked` example above tests the writer and uses a fixture label that the profile readers reject. To inspect scores, use the [generated rosette walkthrough](roi/EXAMPLE.md) or the [built-in Depth Desk demo](profiles/DESK.md#try-the-generated-example). Choose an exact map pixel to see the depth scores at the same location, with uncomputed planes marked separately. The preview uses invented data. For [one native map](profiles/LARGE.md#zooming-one-saved-native-map), the revised reader peaked at 365 MiB through a simulated zoom, down from 662 MiB. Passing the source box directly to Pillow rendered the zoomed view faster at a similar memory cost, but changed five of 26 test views. These are distinct model outputs and a zero value alone cannot establish what is in the source.

![Generated Depth Desk preview with aligned map and depth views.](figures/depth-desk.png)

## What to supply

Start in the project directory containing `hecate_rows.py` with 64-bit CPython 3.12. Supply an already rendered, unnormalized uint8 Z,Y,X array, the actual isotropic spacing and the correct depth direction. The fine checkpoint takes at least 64 planes near 2.4 µm. The coarse checkpoint takes at least 16 near 9.6 µm. The adapter accepts local Zarr or NPY and performs no flattening or resampling.

For example, after setup, a forward 9.6 µm CPU job in PowerShell is

```powershell
python -B hecate_rows.py --provider ref/main --input surface.npy --checkpoint weights/hecate_9.6um.pth --spacing-um 9.6 --out result
if ($LASTEXITCODE -ne 0) { throw 'Hecate job failed' }
```

Use a new output directory with an existing parent. The command creates `result/image.png`, `result/image.json` and `result/volume.zarr`. The two heads are distinct. The 3D array preserves input plane order and has zeros outside its half-open `evaluated_z_interval`. Keep all data and derived predictions private.

## Compare with the official CLI

A final run of the released, two-pass Hecate program on the complete coarse field and the wide fine band preserved exactly the same files as Rows. Its largest temporary blend allocation was 1.23 GiB on 9B and 3.92 GiB on the 1667 band. A simple stripe control also avoided those files. Compared with Rows, the stripe control finished sooner in both cases and used more host memory. [All five methods and the separate controls](extension/README.md).

![Peak host memory, temporary files and GPU reservations for five methods on two fields.](figures/additional-fields.png)

## Storage and evidence

The [paired proposal](https://huggingface.co/scrollprize/hecate/discussions/1) already shares a feature pass. Its temporary float32 arrays and preliminary 2D image occupy 265 bytes per XY site for the fine model and 73 for the coarse model. Hecate Rows keeps a patch height of sums and up to 256 rows of output bytes. For a fine field 4,096 columns wide and at least 256 rows tall, those two buffers total 319 MiB. This excludes the source cache, model, batch, codecs, and final files. The [working limits](USAGE.md#capacity-and-recovery) explain when the input layout matters.

The [first comparisons](NOTES.md) cover two fields from one surface and synthetic edge cases. Two of three planned rotations were completed, with a restart between the coarse trials. The [additional fields](extension/README.md) had one observation per method in separate comparisons. They test faithful execution. They do not assess ink quality. Compare against [other implementations](prior.md), including a dense RAM control and an alternative contiguous band, before interpreting the resource measurements. The [reproduction procedure](REPRODUCE.md) separates generated tests, GPU checks and optional timing runs.

The provider source, checkpoints, geometry and predictions are acquired separately. Preserve the upstream [MIT notice](https://huggingface.co/scrollprize/hecate/blob/9cb86e500e944b11a06a7020403cde5dffb5bcb2/LICENSE). The [first benchmark inputs](inputs.md) were cropped from one public surface and pooled in depth for the coarse case. The [additional fields](extension/README.md#scope-and-credits) have separate preparation and credit information. Credit Giorgio Angelotti and coauthors, [Vesuvius Challenge](https://scrollprize.org/data#how-to-cite) and ESRF Grenoble. The reference surface is available under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The published measurements describe computer resource use and agreement on fields selected by geometry. No locations were chosen to exhibit writing. Codex AI agents developed this adapter and its tests. No upstream endorsement is implied.

## Authorship and external dependencies

The original adapter implements the strip reader, ordered accumulation, output scheduling, sparse file writer and measurement tools. It follows the patch, Hann weighting, support and file metadata contracts of the released Hecate provider and the shared-output proposal. A few short literal metadata values and the established CLI names must match those contracts. The provider supplies the neural network, strict checkpoint loader and PNG encoder. Proposal 1 supplies the shared projection implementation. These components are installed separately and retain their own terms and credits. We make no ownership claim to the provider, paired helper, weights or data. The [MIT license](LICENSE) applies to this project’s original code, documentation and generated fixtures. It grants no rights to provider files, weights, scans or third-party material. See the [input attribution and methods](inputs.md) before using any external data.
