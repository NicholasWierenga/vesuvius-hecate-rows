# Follow a rosette through two overlapping regions

Six-petal traces rotate through 16 planes. Find the same bright center in two
different maps, then check an empty corner. The input and both scores are
**synthetic**. This exercise needs no scan, model, provider, weights, GPU or
network connection.

![Synthetic rosette centered in two overlapping regions. The map reads 204 and the selected profile at render Z 3 reads 51.](../figures/regions.png)

From the project root, use 64-bit Python 3.12 with the four
[demo packages](../requirements-demo.txt) installed. Choose a new local
directory under an existing parent. The script leaves the three pairs there.

```sh
python -I -B roi/example.py rosettes
python -I -B profiles/profiles.py rosettes/region-0001 --xy 160 160
python -I -B profiles/profiles.py rosettes/region-0002 --xy 32 128
python -I -B profiles/profiles.py rosettes/region-0003 --xy 0 0
```

Look for `PASS` and **257 of 405 patches** visited by the regional run.
The profile commands use zero-based **X then Y** within each map. The first
and last entries of `head3d_u8` correspond to native Z 3 and 18.

| Bundle | Local X, Y | Parent X, Y | Map byte | Z 3 | Z 18 |
| --- | --- | --- | ---: | ---: | ---: |
| `region-0001` | 160, 160 | 432, 240 | 204 | 51 | 227 |
| `region-0002` | 32, 128 | 432, 240 | 204 | 51 | 227 |
| `region-0003` | 0, 0 | 826, 438 | 0 | 0 | 0 |

For a visual check, open the first **region directory** in
[Depth Desk](../profiles/DESK.md). Inspect X 160, Y 160 and step from Z 3
back to Z 2. The byte 51 gives way to an unscored plane. In the third region,
Z 3 is scored and the absent tile supplies a zero fill. The reader leaves
source support unknown even there.

```sh
python -B profiles/depth_desk.py rosettes/region-0001 --open
```

The viewer should label the pair as generated. The paired format requires
`hecate_9.6um.pth` as a layout identifier. **No checkpoint is loaded.**
`index.json`, every `image.json` and every `volume.zarr/.zattrs` carry
`synthetic_demo: true` and `checkpoint_loaded: false`. The profile CLI
omits these flags, so keep the synthetic label with any copied readings.

## Check the center by hand

Add each box's first two `box_xyxy` entries in `index.json` to its local
coordinates. Both centers land at (432, 240). The windows keep their overlap.
The upper bounds of each box are exclusive.

At the hub, the input ramps from 48 at Z 3 to 228 at Z 18. The toy callback
uses base-two log odds `L` and converts a score to `round(255 / (1 + 2^(-L)))`.
Its patch and batch bias vanishes at a peak of 228, so every patch here
predicts the same score before weighting.

- The map uses `L = (228 - 132) / 48 = 2`. The byte is 204.
- The depth score uses `L = (input - 120) / 24 + (k - 9) / 6`. The callback
  receives reversed planes, so `k = 18 - Z`. At Z 3 this gives −2 and byte
  51. At Z 18 it gives 3 and byte 227.

The writer restores increasing native depth order. Keep the two profiles in
that order when comparing them. The map has its own score, distinct from the
profile maximum.

## Stay on the same parent pixel

Open the whole generated set from the checkout root.

```sh
python -B profiles/depth_desk.py --regions rosettes --open
```

The first region opens on the center at local (160,160). Inspect render Z 3.
Choose the second region in **Matches**. The selected address remains
(432,240) on the prepared parent and Z stays 3. The local address changes
to (32,128). In contrast, typing the previous local (160,160) into the
second region would select (560,272) and give a different map byte, 74.

Open the third region and inspect its local (0,0). The scored depth has a
zero byte. Try an unscored Z as well. The viewer distinguishes these states.
[Region navigation](../profiles/DESK.md#open-a-region-set) explains how to
restore the previous selection and how the private address is handled.

## What passes

[The example](example.py) runs the whole 21 × 481 × 871 parent through
`run_rows` and independently requests three boxes from `predict` on the same
read-only bytes. Away from the hubs the toy logits depend on patch origin,
active batch and slot. The two paths share the toy scoring rule and
quantization. The script reopens every PNG and Zarr, compares every decoded
byte with its parent slice including unscored depths, and checks the selected
points with both readers before moving the output into place. This exercises
the regional scheduler and writer. It gives no measure of model accuracy.

The regional plan allows 32 MiB for major arrays, including a 1 MiB tile
cache. Overlap counts toward each box. The generated field and full reference
each take about 8.4 MiB for their volume alone. Python, temporary arrays and
codecs add to process memory. Keep this full-reference check small.
