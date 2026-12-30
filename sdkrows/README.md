# Paired Hecate output in Ink SDK

Use `sdkrows.infer_rows` for a 2D probability map and a depth volume in **one direction**. The model heads share a traversal. Rows blends overlapping patches as it goes. The SDK writes both products. Allow RAM for a full uint8 output volume alongside the input, model, maps and working buffers. This route has no restart journal.

## Check the collector and metadata offline

Use a trusted checkout containing `sdkrows/` alongside [hecate_rows.py](../hecate_rows.py) and [stream_core.py](../stream_core.py) from Rows revision `8eb3e859e573b02dafecf52f8e3f3ca4fc084856`. Verify the raw SHA-256 of all six adapter modules against [SOURCE.sha256](SOURCE.sha256), resolving names relative to `sdkrows/`. From the repository root use 64-bit Python 3.12 or newer with NumPy.

```sh
python -I -B sdkrows/check_offline.py
```

Expect `PASS 5 generated paired collector checks and 8 metadata checks` and exit code 0.

- Five generated cases check the collector’s output bytes, overlap, clipped edges, blank input and counters.
- Eight cases check the in-memory volume attributes for both pitch families and both directions at nominal and slightly offset spacings. They check ZYX axis labels, evaluated intervals, nominal pitch and exclusion of a synthetic checkpoint name. Descriptive fields use the Rows formatter as their reference.

The [offline check](check_offline.py) needs no SDK or model and writes no results. It cannot verify input calibration, SDK compatibility, model predictions, receipts or a saved Zarr group.

## Optional local Python example

**The CPU example can stop at the SDK’s liveness check.** On one generated 109 × 384 × 337 array, the single-thread FP32 run at batch size one raised `DegenerateMapError`. Its map had a standard deviation of 0.0134, below the SDK threshold of 0.02. The SDK left a receipt and marked the directory `LANE_NOT_USABLE`. Exclude such a pair from analysis. A successful offline check does not guarantee a usable map.

In a separate generated test, this adapter matched the stock SDK on all 458,595 map values and 49,986,855 depth values. That test used a different input, CUDA BF16, batch size two and the warning policy. All four tested routes passed the liveness check. Both this adapter and a wrapper around the existing shared helper used 12 feature batches and one volume write. Stock used 24 batches and two writes with separate work and output folders. These tests establish software compatibility only. They cannot tell us whether a prediction is correct on a scroll.

[The Rows license](../LICENSE) covers this adapter. Each external dependency keeps its own terms. Check software, model and data permissions separately. Use only your own generated input and independently permitted local components.

- Use a sibling `ink-sdk/` checkout of LimeGS/ink-sdk 0.1.2 at `74a821703246a1433b191b881da77c33d8343b38`. The adapter calls internal SDK functions. Use the SDK dependencies and its `hecate` extra, including Pydantic 2, tifffile, Zarr 3, PyTorch and SciPy. The stock CLI and `InkSDK.infer` do not select Rows.
- A separate sibling `generated-run/` holds your `generated.npy`, an already configured `models/` tree and [hecate_shared_output.py](https://huggingface.co/scrollprize/hecate/blob/24a28567c71ef9dd954a3367779c5f8a3481ad78/hecate_shared_output.py) from darthceltic85’s single-pass proposal at `24a28567c71ef9dd954a3367779c5f8a3481ad78`. The adapter checks [provider and helper digests](provider.py) and verifies the checkpoint at `profile.checkpoint_path(sdk.models_dir)`. Keep dependencies fixed and preserve exact file bytes, including line endings.

The forward example needs uint8 ZYX with at least 64 planes and isotropic pitch within 2% of 2.4 µm. Supply the true pitch. Use a fresh isolated Python process (`python -I -B`) from the trusted Rows root. Keep the input fixed and reserve the new output directory for one writer.

```python
from hashlib import sha256
from pathlib import Path
import sys

repo = Path.cwd().resolve()
src = (repo.parent / "ink-sdk" / "src").resolve(strict=True)
local = (repo.parent / "generated-run").resolve(strict=True)
sys.path[:0] = [str(repo), str(src)]

import ink_sdk
from ink_sdk import InkSDK
from ink_sdk.profiles import load_profile
from sdkrows import infer_rows

if Path(ink_sdk.__file__).resolve() != src / "ink_sdk" / "__init__.py":
    raise ImportError("Unexpected SDK origin")

toml = src / "ink_sdk" / "profiles" / "hecate-2.4um.toml"
pin = "e652b3273d0130e6c3cc17e042cde70e79410c35b0ec47977e6eb108667b42a8"
if sha256(toml.read_bytes()).hexdigest() != pin:
    raise ValueError("Unexpected SDK profile")

profile = load_profile(toml)
sdk = InkSDK(models_dir=local / "models", device="cpu")
ctx = sdk.context(output_3d=True, batch=1, amp="fp32", on_degenerate="fail")
pitch_um = 2.4  # Actual spacing of the generated array
segment = sdk.segment(profile=profile, ctx=ctx, surface_volume=local / "generated.npy",
                      pixel_um=(pitch_um,) * 3)
result = infer_rows(segment, profile, ctx, out_dir=local / "paired",
                    helper=local / "hecate_shared_output.py")
print(result.primary, result.receipt["liveness"][result.primary]["verdict"])
print(result.volume.evaluated_z_interval)
```

## Read the pair

Require a successful return, `forward ALIVE` and `execution.hecate_rows.backend` equal to `rows` in `INK_SDK_RECEIPT.json`. Check the training-overlap status. Liveness screens for degenerate maps. Arbitrary generated inputs can fail this gate even when the collector passes. Passing cannot establish ink or text.

- `probability.npy` stores float32 YX scores from bytes divided by 255. `preview.tif` is for display. `result.primary_map.valid` marks columns with any nonzero input across all prepared planes.
- `ink_3d.zarr` is a v2 group. Array `0` holds uint8 ZYX scores in prepared input order. Read the half-open `evaluated_z_interval` from its attributes. Zeros outside that interval mean unevaluated.

For registration, use `result.volume.pixel_um` or `input.pixel_um` in the receipt. These describe the prepared grid, here the supplied pitch with XY origin `(0, 0)`. The Zarr `spacing_um` attribute records the nominal model pitch of 2.4 µm.

The full SDK can query device availability even on CPU. Keep receipts, paths, caches and diagnostics private. A failure can leave files and a receipt. Exclude interrupted runs and any directory marked `LANE_NOT_USABLE`. Keep the failed directory separate. Use a fresh destination for any future job.
