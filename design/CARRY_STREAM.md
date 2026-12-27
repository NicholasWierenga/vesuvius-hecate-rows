# Replay a complete generated carry stream

This small CPU check runs three ways to blend the same artificial patches. S uses [row streaming](../stream_core.py). C uses the [carry control](carry.py). Direct-loop C2 copies the spill one accumulator plane at a time.

## Run from the checkout root

Use a trusted checkout containing `design/check_carry_stream.py`. The baseline functions are from revision `8312af8cade835d6d4e19e87151108d47e663949`. Use LF line endings, 64-bit CPython 3.12, NumPy 2.5.5 and Pillow 13.0.0. The script checks the two source files and the exact in-memory C2 revision before running them. It accepts no arguments. No scan, model, GPU, Zarr, network connection or output directory is needed.

```sh
python -I -B design/check_carry_stream.py
```

Expect a zero exit and `PASS` for the three streams. If a revision check fails, confirm the two source versions and LF line endings. Do not change the expected identities to fit a local edit.

## What is checked

The input is a generated 109 × 858 × 751 array, read one stripe at a time. Artificial float32 calculations supply two heads. Both have a positive contribution on otherwise zero pixels in an active patch, so omitting a blank window's denominator can change the answer. The test includes 23 independent point calculations. At the checked point **Y 128, X 128**, three of the four covering windows are blank. Retaining their weights makes both the map score and Z 23 score round to zero. Dropping the blank weights would give 20 and 31 in this artificial example. The real model adapter masks unsupported columns, so this is a test of the blend arithmetic alone. The command reports a pass or stops at a failed assertion. It does not print individual scores.

- Seven reads cover Z [22, 86) in order. The depth stream keeps [23, 85).
- Thirty origins form fifteen nominal pairs before blank filtering. Three pairs cross row boundaries. Four blank patches leave 26 active slots in fourteen calls. Five raw input samples are checked per active slot.
- Windows are 256 square at stride 128, with the last origins shifted to Y 602 and X 495. The final horizontal step is 111 pixels. The last slab is 62 × 90 × 239. Carry moves 128 rows three times, with 128, 128 and 90 useful rows. In the last move the 90 rows are finished and waiting for output.
- This fixture takes the inner 256 taps of a length-258 Hann curve, casts them to float32 and forms their outer product. It uses no further peak normalization or weight floor. The original quantizer divides in float32, clips to [0, 1], scales by 255 and rounds ties to even.
- All three paths must agree on digests of the selected inputs, 644,358 map bytes, 39,950,196 depth bytes in slab order and the in-memory level-zero PNG. The decoded PNG must equal the raw map. Compare encoded PNG bytes within the same library build.

[Compare the separate full-width measurements](BANDS.md) for what changed in peak memory.

## Which C2?

This script changes one assignment in the complete pinned carry source **in memory**. It iterates over the accumulator planes directly and leaves the following clear in place. The earlier [C2 example](CARRY2.md) extracts definitions and calls the checked `move_tail` helper. The implementations express the same copy idea through different call paths. Neither changes the checkout or adds a launcher option.

The check gives a small, reproducible test of ordered work and output agreement. Shared code can still contain a common error. This is simulated arithmetic with no learned predictions. The check does not measure memory or elapsed time. Reproducing a full-width Windows peak would require the actual large generated workload, fresh workers and OS Job Object accounting over each complete process tree through exit. Array sizes, Python allocation tracking and sampled working sets answer different questions.
