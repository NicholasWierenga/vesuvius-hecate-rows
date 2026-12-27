# Depth Desk

Click a pixel in the learned Hecate map to inspect its separate 3D scores at the same X and Y. The depth plot and both local sections follow the selection. Open a completed native bundle directly, without a catalog, TIFF conversion, model or checkpoint.

![The generated Depth Desk example shows two local sections beside a depth profile and a linked overview.](../figures/depth-desk.png)

## Try the generated example

Start at the project root in the same Python 3.12 environment as [Hecate Rows](../README.md). Install the [model-free packages](../requirements-demo.txt) once. The demo fabricates the map and the depth scores locally. It needs no model, GPU, account, external request or real data.

```sh
python -B profiles/depth_desk.py --demo --open
```

For a completed local Hecate output, supply its directory instead.

```sh
python -B profiles/depth_desk.py "PATH_TO_COMPLETE_BUNDLE" --open
```

Omit `--open` to choose when to visit the printed address. Stop with Ctrl+C. Keep the local session URL private. The generated demo uses a temporary directory removed on clean exit. A matching `synthetic_demo` declaration on both sidecars keeps the demo badge when opened directly. Without that flag, “Local bundle” indicates only how the files were opened.

## Open a region set

Follow the [generated exercise](../roi/EXAMPLE.md) to find the same point in overlapping maps. See the [keyboard walkthrough](REHEARSE.md) to check focus and uncommitted edits. A set mixing marked demo regions with unmarked ones is refused.

Use this mode only for a trusted, completed local `hecate-rows-roi-v1` export. Choose the folder **containing** `index.json` and its ordered `region-0001`, `region-0002`, … directories.

```sh
python -B profiles/depth_desk.py --regions "PATH_TO_REGION_SET"
```

Open the printed private loopback address. Add `--open` to open it automatically. Keep the set unchanged until you stop the server with Ctrl+C. Ordinary single-bundle and demo commands do not search for an index.

- **Parent X and Y** are the column and row in the **prepared input grid**. A band starts at its own Y 0. For the [1667 example](../roi/RESULTS.md) add 19,200 to the parent Y to recover the original surface row. **Local X and Y** start at the top left of the active region. The parent coordinates equal the local coordinates plus the region's left and top bounds. All indices start at zero. In a box `[101,81,360,212]`, X 359 and Y 211 are included. X 360 and Y 212 are excluded.
- **Go** finds a parent pixel. It keeps the current region when possible and otherwise chooses the first matching box in request order. A gap leaves the selection unchanged. **Open** and **Matches** return focus to a pending parent coordinate. Press Enter to inspect it or Escape to restore the selection, then switch regions. Selecting a new pixel on the map commits a new position and replaces any pending parent coordinates. The ordinary **Inspect** fields still take local XY.
- **Matches** lists every region containing the selected pixel, including identical boxes. Activate a match to keep the parent address and the same native render Z. Each page reads its own bytes. Inspect each result if they disagree. The viewer neither averages overlaps nor picks a winner. The Z index is already in native order. An unscored plane stays unscored.
- **Filter** narrows the ordered names. Select a region and choose **Open**. If it cannot contain the current pixel, the picker tells you it will open at its center. Apply or cancel any local draft first. A different region opens in the same tab and resets zoom. After an initial map error, use **Open** on the same region to retry the requested position and Z. A manual browser refresh starts at the region center and default depth.
- **Copy local XY** still supplies the selected bundle's coordinates for `profiles.py`. It excludes the parent address, bundle identity and Z. Keep these separately in permitted private notes. Do not use Copy if a clipboard transfer is inappropriate.

The reader accepts 1–256 sequentially named regions, an index up to 128 KiB, and positive parent dimensions below 2³¹. The ordinary per-pair limits still apply. Opening a set checks the index, metadata and PNG headers. The server keeps at most one decoded region map and its bounded tile cache. Switching back can require another decode. For a repeated comparison, separate tabs with individual bundles can avoid that reload.

When a local `launch.json` accompanies the set, Depth Desk checks the parent shape and ordered boxes against the index and compares the spacing, depth direction, stride, precision and checkpoint name with the pair metadata. It refuses a mismatch. The launch record stays on the server and must fit in 64 KiB. Older exports and the generated exercise can open without it. If you expected a launch record, verify that it is present before opening.

The directory and its origins must come from a trusted producer. Agreement between records cannot authenticate files, source claims or crop positions. For a cropped input, apply a separately verified source offset to **parent** XY after adding the region origin. The viewer does no source translation. A removed chunk can look like intentional sparse fill. For a changed or damaged set, stop and verify the original export. Render coordinates do not locate points in a physical scan.

## Four checks on the generated demo

1. At X 768, Y 512 the map byte is 225. Enter render Z 8 and press Enter for a 3D byte of 239. Type 15 without leaving the field. The draft indicator appears and the label still says render Z 8. Press Enter and the byte becomes 132.
2. Inspect X 1, Y 0 and select render Z 3. A stored tile supplies the byte 0. Input support stays unknown.
3. Inspect X 1536, Y 1024 at render Z 3. The 3D tile is absent. The zero comes from the array's fill convention.
4. Step back to render Z 2. This plane is unscored. There is no 3D score to report.

## Inspect the grid

Use the numeric **Render Z** field for exact depth. A short section display can have fewer vertical pixels than depth planes. A click can then select a neighboring plane. If you reach Z 25 and want Z 24, press `[` once on the map, or type 24 in **Render Z** and press Enter. Check the selected Z in the score readout. The wheel zooms the map but may change a focused number field. On a narrow display the status stays in the page flow so the depth values remain visible when you scroll. Very short displays still need scrolling.

If the same map value appears at another local address, check the [parent coordinates and depth profile](../roi/LOCATIONS.md) too.

- **Select** by clicking the large map, clicking the overview, or entering an exact zero-based column X and row Y. Press Enter or **Inspect** to apply typed coordinates. Press Escape to discard a draft. The chart header identifies the committed pixel. Outside input fields, use arrow keys for one-pixel steps.
- **Navigate** by dragging the map, using the wheel or the zoom buttons. Press **1** to request one-to-one scale centered on the selected pixel. Check the resolution badge. Views wider or taller than 2,048 pixels can still use averaged data at this zoom. **F** fits the entire map. Reduced previews use Pillow’s BOX filter. At extreme reductions, rounding can change even a uniform strip. A click is mapped back to the native grid, rounding down inside the image bounds. The numeric readout always uses the original PNG byte. Use 1:1, a larger zoom or the number inputs when a displayed pixel covers multiple samples.
- **Choose depth** by clicking or dragging along the plot, moving the slider, typing a Z index or using **[** and **]**. Press Enter or leave a valid Z field to apply it. Escape restores the committed value. Dots, where space permits, identify individual samples. Lines connect neighboring samples for display. Only integer planes have values. Hatched margins are unscored. A valid zero is different from an unscored plane.
- **Check context** in the two local sections. X × Z fixes Y, and Y × Z fixes X. Both show up to 64 neighbors on each side. Z increases down the sections and to the right along the profile. Click a section to move the location and depth together. The mint guide marks the selected column and the orange guide marks the current plane. Sections fit each axis separately. Clipped spans change apparent slope and width. The plot and both sections include logical zero fills. Only the selected 3D byte has a storage label.

**Copy XY** copies a JSON list containing just the selected pixel. It cannot identify the bundle, restore Z or declare input support. Keep a private note of the verified run and render Z separately. Your system clipboard may retain or sync this data. If clipboard access is denied, the status line shows the JSON for manual copying. A failed point clears the prior score and disables copying. Retry with **Inspect**. A failed map keeps its own warning. Use **Fit** to retry that view.

To repeat a query, use the same verified bundle and a local file containing the copied JSON. For example, when 15 is a known reference plane in that render, the second command also returns signed offsets from it.

```text
python -B profiles/profiles.py "PATH_TO_COMPLETE_BUNDLE" --points points.json
python -B profiles/profiles.py "PATH_TO_COMPLETE_BUNDLE" --xy 255 256 --reference-z 15
```

The reference index supplies context for the whole profile. For a particular Z, find its position in `z_native` and use that position in `head3d_u8`. A plane missing from `z_native` is unscored. Batch queries are usually simpler in this CLI.

### Reading the scores on a phone

Both captures show the same [generated rosette](../roi/EXAMPLE.md) at local X 160, Y 160, render Z 3. Both 390 × 844 viewports have reached the bottom of the page. The earlier status bar covered the numbers. You can now see the map value and the value at the selected depth together.

| Earlier layout | Revised layout |
| --- | --- |
| ![The status bar covers the two readings above the profile.](../figures/rosette-earlier.png) | ![The map byte 204 and depth byte 51 are visible below Render Z.](../figures/rosette-revised.png) |

On a narrow screen, **Copy** can scroll to reveal a confirmation. The button may move. Check the message before tapping again.

## Required input

Supply a trusted, stationary local directory containing the original matching `image.png`, `image.json` and `volume.zarr`. The supported layout is the paired Hecate output with a single-channel 8-bit PNG and Zarr v2, unsigned 8-bit Z,Y,X, 1 × 256 × 256 file-per-chunk tiles, dot keys, C order, Blosc Zstd and zero fill. The reader cross-checks sidecars, dimensions, spacing, order, depth interval, model profile and selected tile frames. It rejects cropped or transformed products that disagree with their sidecars. It cannot authenticate identity or detect every incomplete copy.

- Verify the export separately before use. Missing in-range Zarr chunks read as logical zero. This is correct for omitted all-fill tiles in a complete bundle. A lost tile can look identical. The viewer does not scan the volume for stray keys or inspect unscored planes. Do not use a pending directory, edit files in place or combine products from different runs.
- The reported Z is in the supplied render, including on reversed runs. The writer has already restored input order. A coarse render can be depth-pooled, and a crop can have a separate origin. No raw scan coordinates, physical surface or sheet identity are inferred.
- Scores are separate quantized head bytes on a fixed 0–255 scale. Divide by 255 for the quantized model value. The model produces the 2D map separately from the 3D samples. Masking or quantization can result in zero. The paired files alone cannot establish CT support, ink, text or meaning.
- Full 2D grayscale pixels are kept in memory. The viewer accepts at most 384 Mi pixels and at most 131,072 pixels on either XY axis. For memory estimates and the Pillow 13.0.0 banded path see [Opening and zoom](LARGE.md). For copied outputs, [check completeness](../COPY.md) first. The sparse reader may have a lower default Pillow image-size limit. For a trusted complete local bundle, [set an explicit cap on pixels for a single query](README.md#query-a-large-local-map) after verifying the size, origin and required memory. The Zarr volume is read on demand. One selection touches at most three spatial tiles per evaluated plane, up to 186 distinct tile keys for fine and 48 for coarse. The 256-entry cache holds at most 16 MiB of decoded tiles, separate from the PNG, Python, codecs and browser memory.
- The application does not save a selection history or contact external services. During a region change, a URL fragment briefly carries the prepared parent X, Y and Z. The browser or terminal can retain addresses. Use a private session for sensitive work. The loopback service returns map regions and numerical profiles to your own browser. Run only on a trusted machine and use permitted data privately. The tool supplies no data permissions.

## Check the source package

From the project root run `python -B -m unittest discover -s profiles -p test_depth_desk.py`. The tests generate synthetic values, compare to the sparse reader, check section ordering and sparse edges, reject mismatches, and briefly exercise an isolated local server. They require no real data or browser.
