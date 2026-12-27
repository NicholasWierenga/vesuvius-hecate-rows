# How much memory does the viewer need?

Depth Desk keeps one grayscale map in RAM. A map with width W and height H costs W × H bytes after decoding. That is just the pixel buffer. Allow more for Python, the PNG decoder, previews, the Zarr tile cache and your browser. If you already know the coordinates, consider the [profile command](README.md#query-a-large-local-map).

A reduced view of the **entire map** now reads the resident image directly. The earlier viewer copied it before resizing. A translated crop can still be expensive. The additional large-crop path applies only above 33,554,432 input pixels and only with Pillow 13.0.0. It processes bands in the same resize order as crop-first BOX sampling. Smaller crops and other Pillow versions retain ordinary cropping. None of these changes alters the source or native scores.

## Opening two existing outputs

On Windows we compared [the earlier reader](https://github.com/NicholasWierenga/vesuvius-hecate-rows/blob/fa786900407bde1db87989c3b08abeade6ad6e79/profiles/pair_data.py), the revised reader, an intermediate version that skips only the full-map copy, and a bare Pillow reader. These are the [two previously measured fields](../extension/README.md). A 2D reader alone omits the paired viewer's dependencies and protections.

| Peak working set through overview and fit, MiB | Earlier | Revised | Skip full copy only | Bare Pillow |
| --- | ---: | ---: | ---: | ---: |
| 9B, 5,308 × 3,671 coarse map | 92.63 | 74.01 | 73.90 | 46.80 |
| 1667, 15,827 × 1,024 band | 83.10 | 67.56 | 67.38 | 40.13 |

Each value is the median of four fresh processes, with method order balanced. The median **paired** reductions against the earlier reader were 18.64 and 15.47 MiB. These differ slightly from subtracting the displayed medians. Neither field activated the additional large-crop path.

The saving was largest at opening. In a separate instrumented pass, after one near-full offset crop, the cumulative peak differences shrank to about 2.2 MiB and 1.0 MiB. Wall time through opening ranged widely. The revised viewer started sooner on one field and later on the other by median wall time. There is no general speed claim.

We checked 23 map requests per reader per field, including a repeat, against separate row indexing followed by the same Pillow encoding. All 184 encoded responses and decoded pixel arrays agreed. These checks warmed the filesystem before timing. They used the local Python interface without a browser or model and read no volume tiles.

## Zooming one saved native map

We opened an existing **21,231 × 14,682** PNG of the [PHerc. 9B surface](../extension/README.md#scope-and-credits) at 2.401 µm native resolution. The smaller map above comes from the same surface at a coarser level. Banding saved a median **165.85 MiB through the first wheel zoom** and **165.87 MiB through two subsequent pans** against a reader that already skipped the full-map copy. Passing the source box directly to Pillow used about the same peak memory as banding and rendered the wheel view faster (80.41 versus 125.10 ms). Both pan calls were faster too. That shortcut matched all five ordinary views but differed on five other checks. We kept banding to preserve crop-first display values on the tested requests.

| Reader | Peak through Fit, MiB | Peak through wheel, MiB | Peak through pans, MiB | Wheel call, ms | Launch through wheel, ms | Exact checks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Earlier reader | 662.26 | 662.26 | 662.26 | 116.48 | 1,305.52 | 26/26 |
| Skip full copy only | 365.16 | 530.89 | 530.91 | 121.41 | 1,192.54 | 26/26 |
| Revised reader with bands | 365.09 | 365.09 | 365.09 | 125.10 | 1,206.00 | 26/26 |
| Direct source box in the same reader | 365.02 | 365.02 | 365.02 | 80.41 | 1,127.04 | 21/26 |
| Bare Pillow with integer crops | 338.18 | 503.70 | 503.73 | 117.50 | 747.52 | 26/26 |

We simulated overview, Fit, a centered 1.35× wheel zoom and two pans on a 1,200 × 800 map canvas. Times and cumulative worker peak working sets are medians of four fresh Windows processes per method. Savings use within-block differences. The wheel call includes PNG encoding with the map already loaded. Launch time also includes startup and decoding. Bare Pillow omits some reader checks. Separate validation warmed storage and compared PNG bytes and decoded samples against independent row indexing using the same Pillow 13.0.0 filter and codec. The measurements cover the Python map interface. They exclude browser memory, volume reads and inference. Other work on the PC continued during these runs. A worker’s cumulative peak can reflect an earlier operation.

The five disagreements came from two rectangles just above the large-crop threshold, two cases near the resize pass-order switch and one thin strip. These differences affect the preview. **Inspect** reads the original PNG value. The earlier viewer and both revisions refer to the same model output. Using the resident map directly saved most of the memory at opening. Banding helped once the view included a large translated crop.

## Large partial views on invented maps

The following tests isolate the extra change beyond skipping a redundant full-map copy. In each case a translated inset was displayed at 861 × 573. Peak working set includes the process and loaded source. These are single generated runs per method and shape.

| Generated map, W × H | First crop | Full-copy bypass alone, MiB | With banded crop, MiB |
| --- | --- | ---: | ---: |
| 16,387 × 11,519 | 16,377 × 11,505 | 422.04 | 246.04 |
| 7,099 × 18,413 | 7,089 × 18,399 | 305.64 | 185.07 |

All eight requests across the two sequences matched crop-first resizing, including 4,516,280 decoded pixels. Passing an offset box straight to Pillow is simpler and often matches. It differed on 1,079 of 8,493 further generated cases. The banded path matched all of them. The two-axis rounding order matters for exact output. A matching display still cannot establish the correctness of the underlying model.

## Check your installation

Use the [demo environment](../requirements-demo.txt) and run from the checkout root.

```sh
python -B -m unittest discover -s profiles -p "test_map_resize.py" -v
```

These small generated checks exercise routing and byte equality. They do not reproduce the resource measurements. Verify the [original export](../COPY.md) before inspection. A missing or altered file can change the result even when the remaining files open successfully.
