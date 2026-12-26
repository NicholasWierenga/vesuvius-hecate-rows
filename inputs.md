# Hecate public surface inputs

## Selection and attribution

Use the first PHerc0139 row in the aligned table of the [Scroll Prize 9 µm dataset notes](https://huggingface.co/buckets/scrollprize/datasets/resolve/ink_9um/README.md), whose annotation alias `pherc0139-w016` maps to public segment **20250108000004-w029_2025010827**. The identifier in the volume URL governs. This is an ordinary published surface chosen from documentation and shapes only. It is suitable for engineering tests. Treat training exposure as possible. The two spacings are derived from the same scan and have different fields of view. They are not independent biological examples or an accuracy comparison.

[PHerc. 139, Vesuvius Challenge](https://scrollprize.org/data_browser/PHerc0139), ESRF Grenoble, scan `20251205005141`, volume `20260102150214`, 78 keV, 2.399 µm. Credit Giorgio Angelotti et al., *Vesuvius Challenge – CT Scans of Herculaneum Papyri*, Vesuvius Challenge. Follow the [full author list and citation](https://scrollprize.org/data#how-to-cite). Both the catalog and the [open-data license](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/LICENSE.txt) identify [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Keep use noncommercial, give credit, link the source and license, and describe changes such as cropping, depth pooling or reversal. Keep all actual data and predictions local. [Hecate](https://huggingface.co/scrollprize/hecate/blob/9cb86e500e944b11a06a7020403cde5dffb5bcb2/README.md) and its [MIT notice](https://huggingface.co/scrollprize/hecate/blob/9cb86e500e944b11a06a7020403cde5dffb5bcb2/LICENSE) are separate, copyright 2026 Vesuvius Challenge.

## Source and format

The common public prefix is

```text
https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/segments/20250108000004-w029_2025010827/surface-volumes/2.399um-0.22m-78keV-volume-20260102150214.zarr/
```

[Axes and pitch](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/segments/20250108000004-w029_2025010827/surface-volumes/2.399um-0.22m-78keV-volume-20260102150214.zarr/.zattrs) are in Z,Y,X order, in micrometers. [Level 0](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/segments/20250108000004-w029_2025010827/surface-volumes/2.399um-0.22m-78keV-volume-20260102150214.zarr/0/.zarray) and [level 2](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/segments/20250108000004-w029_2025010827/surface-volumes/2.399um-0.22m-78keV-volume-20260102150214.zarr/2/.zarray) are uncompressed Zarr v2, C order, `|u1`, 0 fill, no filters, slash-separated keys, chunks 109 × 128 × 128. The arrays are flattened surface renders. Their positions do not directly index the raw scroll volume.

The [inference code](https://huggingface.co/scrollprize/hecate/blob/9cb86e500e944b11a06a7020403cde5dffb5bcb2/hecate.py#L287-L356) takes a local 3D unnormalized uint8 array in ZYX order, either `.npy`, a Zarr array or a group with array `0` by default. It does no resampling. Declare the actual isotropic pitch via `--spacing-um`. The script allows 2% deviation from its nominal pitch. The physical sampling must be checked independently. Record any depth reversal. Acquisition order can be used as a deterministic default for implementation parity without asserting that it is the correct face orientation.

* Fine input uses all 109 planes of L0 at 2.399 µm. Hecate uses 64 × 256 × 256 patches and divides by 200.
* Coarse input starts from L2 at **2.399 × 9.596 × 9.596 µm**. Follow [Villa's pinned 21-plane preparation](https://github.com/ScrollPrize/villa/blob/47a9c37f6f8e99afdab47bb46ad425aa726f5dc0/ink-detection/scripts/prepare_9um_isotropic_input.py) as documented for the [9 µm pipeline](https://huggingface.co/scrollprize/ink_9um/blob/main/README.md#L40-L43). Select planes `[13,97)` using `ceil((109-84)/2)`. In float32, reshape to `(21,4,H,W)`, mean over the four consecutive planes in each group, apply `np.rint` and convert to uint8. The result has 9.596 µm pitch on all three axes. Hecate uses 16 × 64 × 64 patches and divides by 255. This is a derived input, not a second acquisition. The separate native 9.362 µm scan falls outside Hecate's 2% spacing check. Simply taking L2 without Z pooling leaves anisotropic spacing.

## Fixed requests

For each level and XY axis of length N use center `128*floor(N/256)`, the geometric center rounded down to the 128-pixel chunk grid. Subtract and add half of the requested side. Use half-open pixel bounds and inclusive chunk coordinates. Index the full-resolution Z chunk at zero. Pool only after reading the selected coarse planes. Preserve the full input depth for both directions.

| Item | 2.4 µm nominal | 9.6 µm nominal |
| --- | ---: | ---: |
| Source ZYX shape | 109 × 28080 × 28880 | 109 × 7020 × 7220 |
| Center Y,X | 13952,14336 | 3456,3584 |
| Source Z,Y,X slice | [0:109,11904:16000,12288:16384] | [13:97,1920:4992,2048:5120] |
| Public object keys | 0/0/Y/X, Y 93–124, X 96–127 | 2/0/Y/X, Y 15–38, X 16–39 |
| Nominal full objects | 1024 × 1,785,856 B | 576 × 1,785,856 B |
| Object body upper bound before retries | 1,828,716,544 B (1744 MiB) | 1,028,653,056 B (981 MiB) |
| Model input ZYX | 109 × 4096 × 4096 | 21 × 3072 × 3072 |
| Local input payload | 1744 MiB | 189 MiB after pooling 756 MiB of source planes |
| Hecate input Z interval, forward / reversed in original order | [22,86) / [23,87) | [2,18) / [3,19) |
| Scored 3D Z interval, forward / reversed in original order | [23,85) / [24,86) | [2,18) / [3,19) |
| Default XY stride, starts per axis | 128, 31 | 32, 95 |
| Patch origins per output per direction | 961 | 9025 |
| Patch input samples per pass before skipping empty patches | 4,030,726,144 | 591,462,400 |
| 2D temporary file payload | 144 MiB | 81 MiB |
| 3D temporary file payload | 4160 MiB | 612 MiB |
| Uncompressed 3D result payload | 1744 MiB | 189 MiB |

The combined upper bound for source-object bodies is 2,857,369,600 bytes before retries or metadata. The 2D estimate includes the uint8 result plane. The 3D estimate includes float32 numerator and denominator. Neither includes framework memory, output compression overhead or staging copies. Both outputs together require two passes in the pinned CLI. Testing both depth directions doubles those counts again. Runtime and nonempty patch counts were unknown when we selected these inputs.

The executed 512² small checks used the same centers at both levels. Fine Y [13696,14208), X [14080,14592) has 9 patch origins. Coarse Y [3200,3712), X [3328,3840) after pooling depth has 225 origins. Both samples cover 4×4 source chunks. The pre-selection note originally considered a smaller coarse sample. Refer to the protocol for final choices.

## Metadata-only checks

Three complete untruncated ListObjectsV2 rows were inspected on each level. Rows are the first, center and last requested Y index. For example, the public listings for [L0 Y109](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/?list-type=2&prefix=PHerc0139/segments/20250108000004-w029_2025010827/surface-volumes/2.399um-0.22m-78keV-volume-20260102150214.zarr/0/0/109/&max-keys=250) and [L2 Y27](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/?list-type=2&prefix=PHerc0139/segments/20250108000004-w029_2025010827/surface-volumes/2.399um-0.22m-78keV-volume-20260102150214.zarr/2/0/27/&max-keys=250) use a 250-key cap. Each response matched its exact prefix, reported KeyCount and expected nominal byte length. The listed checksum algorithm is CRC64NVME, full object. These checks cover 168 of 1600 requested keys. All 168 were listed. They provide no evidence about the actual values or remaining keys. For acquisition, require a complete listing for each row. Never treat access errors as proof of absent objects.

| Level | Y | Whole row listed | Selected X keys listed |
| --- | --- | --- | --- |
| 0 | 93,109,124 | 205,206,205 | 32/32 each |
| 2 | 15,27,38 | 51,53,52 | 24/24 each |

| Public metadata or source | SHA-256 of original bytes |
| --- | --- |
| `.zgroup` | `2b31f1f542fb152b20ff3afe0da0ed76e15b34cd4320854e2d1e6d8671b29d85` |
| `.zattrs` | `bf3fdea7007ac609e4ac21107cfbe4f9480ac240aacf59e21ee3eb8641fe30aa` |
| `0/.zarray` | `bf9a382bca072d7926decce09ebcd76be0989bb8ee624cfed394daf0e85e81f6` |
| `2/.zarray` | `9a06b945d8dcd909de238b88ef43a2ba060d79dc2e939cd3b0e2344e9ef7b61c` |
| Hecate README | `17d7f029ffcff421dbf767c89e0e36a91f141fdfb5a647cc254e4c88cffabe9e` |
| `hecate.py` | `c232c18a1a86cfb91257a00db13288202bb8ae33732ba26f7291a9b8adb8da59` |
| Villa 21-slice preparation | `3afff4f240ff6e09227502f3158af2b9d90888e9e646a388d41477a912dd01af` |
| 9 µm dataset README | `c9a88ff970594fcef3788eb588bb75dbbd0e6436f4812f89074e26c0d9fef7a5` |

This initial source screening used public documentation, code and metadata alone. The subsequent [data preparation](inputs/PREPARE.md) includes the two locked arrays.
