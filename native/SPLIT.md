# Split the native field without changing patch partners

An apparently safe crop can keep every patch that covers a pixel and still change the batches that reach the model. The [strip planner](strips.py) finds the fewest independent, full-width inputs that preserve the original ordered pairs under a limit on temporary mappings. It is specific to the complete PHerc. 9B T2 grid, 21,231 × 14,682, with 256-square patches, stride 128 and batches of two.

Use this plan if you want to run the [paired proposal](../prior.md) or [released two-pass program](../extension/STOCK.md) in smaller pieces. [Rows and simple carry](README.md) can instead keep the running blend in memory and export the field in one job. Run the commands below from the checkout root with Python 3.12. Only the standard library is needed. They read no surfaces, start no inference and create no files.

```sh
python -I -S -B native/strips.py
python -I -S -B native/strips.py --method paired --map-mib 12288 --json
python -I -S -B native/strips.py --method stock --map-mib 8192
```

For an actual native reference, keep 2.401 µm, forward Z, `hecate_2.4um.pth`, BF16, stride 128 and batch two. The paired proposal also needs the separate `ref/pr` program. The released CLI uses `ref/main`. See the [provider layout](../USAGE.md#install-the-providers-and-weights) and [paired reference setup](../REPRODUCE.md#prepare-the-gpu-comparison). The older stock replay covers other inputs.

## Choose a mapping budget

`--map-mib` limits the **combined length of simultaneous writable temporary mappings per invocation**. The default is 8,192 MiB, an example working limit. Choose a value that leaves room for inputs, outputs, copies, assembly and the rest of the machine. File lengths do not give resident RAM, allocated disk blocks or GPU requirements.

For the paired CLI these files take 265 bytes per spatial site. The blend holds 64 depth sums, one map sum and one weight as 32-bit floats, plus a byte per pixel to stage the map. The released program uses separate map and volume passes. Their 9 and 260 bytes per site peak at 260.

| Paired CLI limit | Pieces | Rows across inputs | Windows per traversal | Largest mapping total |
| ---: | ---: | ---: | ---: | ---: |
| 4 GiB | 56 | 35,802 | 36,960 | 3.353 GiB |
| 8 GiB | 14 | 19,674 | 23,100 | 7.378 GiB |
| 9 GiB | 12 | 18,906 | 22,440 | 8.719 GiB |
| 12 GiB | 8 | 17,370 | 21,120 | 11.402 GiB |
| 80 GiB | 1 | 14,682 | 18,810 | 76.931 GiB |

These are **geometry and file-length calculations** before blank filtering. The paired CLI traverses each input once. The stock CLI traverses it twice. The 8 GiB plan for either has 4,290 extra nominal windows per traversal, or 22.8%. At the 13 joins, 2,145 nominal pairs recur. Of those, 1,079 contribute to retained pixels on both sides. The other 1,066 supply only context in one copy. Cache reuse can reduce repeated reads. These counts do not measure model calls or speed.

## Read a row of the plan

Each interval includes the start and excludes the stop. Use all X columns and all 109 Z planes. For example, piece `01` of the default plan uses source rows `[1024,2432)`. Keep local rows `[256,1280)` and place them at global rows `[1280,2304)`. Source chunk row 8 becomes local row 0 in that piece. Its local Zarr output key `23.1.0` belongs at `23.5.0` in the assembled volume. At the bottom, piece `13` keeps local rows through 1,369 inclusive. The first 13 intermediate results have partial final tile rows. Discard those partial rows with the rest of their lower context. The assembled field has 90 valid rows in its last tile row and 239 valid columns in the last tile column.

1. Verify the [original source](SOURCE.md) and retain its pitch, forward depth order and physical origin. For each input translate its Y addresses, keeping present chunks, missing chunks and full depth intact. Never silently synthesize a zero for a failed read.
2. Run the chosen provider separately on each input with the same checkpoint, precision and grid. Verify each completed pair before assembling it. Keep the records private. The [three-region commands](CORES.md) are a different partial check.
3. Copy each retained row once into its global location for both the PNG and full-depth volume. Rebuild the full-field metadata. Keep the patch context outside the retained area out of the result. Do not average overlaps or concatenate encoded PNG files.
4. Compare the assembled outputs against an independently trusted complete pair. Geometry alone cannot establish that inference, masking, encoding or assembly reproduced any scores. The planner supplies row coordinates. You handle copying, execution, assembly and verification. The plan does not enforce runtime limits. The existing three-band checker does not consume this plan.

A straightforward alternative at 8 GiB is to take 1,408 input rows at a time, advance by 1,024 and stop exactly at the source edge. With the same retained rows, that reproduces the paired plan. Adding 256 rows on **each** side of the same 1,024-row interior cores would require 1,536 rows per input. That is 8.048 GiB for the paired CLI, just above the cap. The same inputs fit the stock CLI at 7.897 GiB.

## Why preserve a whole pair?

Imagine one supported column at Y 14,490 and X 21,039, with everything else blank. Four patches include the column. On the parent grid they reach the model in groups of **1, 1, 2** after blank filtering. The final [reference band](CORES.md) starts at 13,824 and keeps that grouping. Starting at 13,952 still includes all four patches, but the groups become **2, 1, 1**. Counting four active patches and three calls would miss the change. This example concerns scheduling. It makes no prediction about the size of a numerical difference.

The scheduler pairs windows **before** it skips blanks. Here, trimming one full row of input chunks (128 pixels) removes 165 window starts. That odd count shifts the pairs. Each row under **Kept** is one model call per traversal.

![The full grid and the reference band starting at Y 13824 call A, then B, then C with D. Starting at Y 13952 calls A with B, then C, then D alone. The final D has no partner.](window-pairs.svg)

## Why 14 pieces at 8 GiB?

The argument assumes independent rectangular inputs on the original grid. Each output pixel must get every contributing nominal window and its ordered companion in one invocation. Preserve the batch layout before checking for blanks. The argument allows any disjoint ownership of the final pixels. Combining unrounded sums across invocations, exploiting known blanks or modifying the provider changes the problem.

1. Mark 56 interior points at X = 21,039 and Y = `256j + 64` for j from 1 to 56. Write `b = 256j`. The patch at `(Y,X) = (b,20975)` contributes, as does the one at `(b−128,20975)`. There are 165 X starts. The rightmost patch at b starts a pair whose companion is the first patch at the next Y start. The two patches together require the full width.
2. With that same width, the patch at b must still be on an even, nonterminal local patch row. The preceding row also contributes, so the local index of b is at least two. The crop must therefore begin at or before `b−256`. Its companion needs space through `b+384` exclusive. For the last mark only, the final Y start shifts back by 38 pixels.
3. A piece assigned k marks needs at least `256k + 384` rows, with a 38-row discount available only to the owner of the last mark. Five marks require at least 1,626 rows even with the discount. Neither method can fit that height at 8 GiB. At most four marks fit per piece. Hence at least 14 pieces are necessary.

The same marks bound the repeated work. Let *m* count the inputs that own at least one mark. All require the full width. An input owning *k* marks needs at least `256k + 384` rows, with a 38-row discount only for the owner of the last mark. Either height needs at least `2k + 2` patch rows. Summing over 56 marks gives at least `14,298 + 384m` input rows and `165 × (112 + 2m)` nominal windows per traversal. At 8 GiB, *m* ≥ 14. A simple fixed split attains both bounds, 19,674 rows and 23,100 windows. Its 4,290 extra windows are unavoidable under these rules. Active calls and elapsed time remain unknown.

For a general maximum height L, an ordinary piece can own at most `floor((L−384)/256)` marks and the last at most `floor((L−346)/256)`. The planner assigns consecutive marks evenly, giving the last pieces any extras. It checks the translated, ordered groups that touch each retained region against the full schedule with [the same geometry check](cores.py) used for the official comparison. At 8 GiB the printed plan attains the lower bound. With a larger allowance the minimum can drop directly from 14 to 12.

Reproduce the bounds, cropped-tail example and threshold tests with `python -I -S -B native/test_strips.py -v`. AI-assisted software and explanation. See the [provider credits](../USAGE.md#install-the-providers-and-weights) and [data conditions](../extension/README.md#scope-and-credits).
