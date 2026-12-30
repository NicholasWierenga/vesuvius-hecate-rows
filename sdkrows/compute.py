"""One paired Hecate pass into the SDK's final uint8 arrays.

The caller supplies a verified, eval-mode provider and its shared-head helper.
Use the published hecate_rows and stream_core modules on the trusted import
path. No file I/O or device initialization is performed on import here.
"""

from contextlib import nullcontext
from math import isfinite
from numbers import Integral
from types import SimpleNamespace


def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _plan(array, pixel_um, model, reverse, stride, batch_size):
    import numpy as np
    from stream_core import Plan

    if len(array.shape) != 3 or np.dtype(array.dtype) != np.dtype(np.uint8):
        raise ValueError("prepared.array must be a uint8 ZYX volume")
    if type(reverse) is not bool:
        raise ValueError("reverse must be a boolean")
    shape = tuple(_positive(n, "axis length") for n in array.shape)
    spacing = tuple(float(v) for v in pixel_um)
    if len(spacing) != 3 or any(not isfinite(v) or v <= 0 for v in spacing):
        raise ValueError("prepared.pixel_um must contain three positive finite values")
    step = None if stride is None else _positive(stride, "stride")
    job = Plan(shape, spacing[0], reverse, step, _positive(batch_size, "batch_size"))
    if any(abs(v / job.nominal - 1) > 0.02 for v in spacing):
        raise ValueError("each prepared axis must match Hecate sampling within 2%")
    if (model.sampling_um != job.nominal
            or tuple(model.patch_size) != (job.depth, job.side, job.side)
            or model.margin != job.margin
            or model.xy_stride != (4 if job.margin else 1)
            or model.divisor != (200.0 if job.margin else 255.0)):
        raise ValueError("model geometry or normalization disagrees with the Rows plan")
    return job


def _collect(job, array, window, evaluate):
    """Copy finalized, clipped tiles synchronously in input Z order."""
    import numpy as np
    from stream_core import SIDE, run_rows

    _, height, width = job.shape
    first, stop = job.span
    image = np.empty((height, width), dtype=np.uint8)
    # Excluded depth margins and layers outside the selected window stay zero.
    volume = np.zeros(job.shape, dtype=np.uint8)
    top = left = 0

    def write3(z, y, x, planes):
        nonlocal top, left
        dy, dx = min(SIDE, height - top), min(SIDE, width - left)
        if ((z, y, x) != (first, top, left) or min(dy, dx) <= 0
                or planes.shape != (stop - first, dy, dx) or planes.dtype != np.uint8):
            raise RuntimeError("unexpected finalized depth tile")
        # Band.finish already undoes reverse input traversal. The slab aliases
        # its reusable buffer, so consume it before the callback returns.
        volume[first:stop, y:y + dy, x:x + dx] = planes
        left += dx
        if left == width:
            top += dy
            left = 0

    stats = {}
    count = 0
    # Exhaust the generator even after the last map row to get final counters.
    for row in run_rows(job, array, window, evaluate, write3, stats):
        if count >= height or row.shape != (width,) or row.dtype != np.uint8:
            raise RuntimeError("unexpected finalized map row")
        image[count] = row
        count += 1
    if count != height or (top, left) != (height, 0) or "total" not in stats:
        raise RuntimeError("incomplete paired output")
    stats.update(tile_count=stats["total"],
                 blank_tiles_skipped=stats["total"] - stats["active"],
                 evaluated_z_interval=[first, stop], reverse=job.reverse, stride=job.step)
    return image, volume, stats


def single_direction(prepared, model, shared, *, reverse, stride, batch_size, precision, device):
    """Return (map_yx_u8, full_volume_zyx_u8, stats) for one resolved direction.

    Keep the caller's batch grouping, model placement and determinism settings.
    The SDK retains the final volume in RAM. Only blending and quantization are
    streamed. The caller owns map conversion, validity, receipts and publication.
    """
    import torch
    from hecate_rows import kernel

    array = prepared.array
    job = _plan(array, prepared.pixel_um, model, reverse, stride, batch_size)
    if model.training or not callable(getattr(shared, "shared_logits", None)):
        raise ValueError("an eval-mode Hecate model and shared_logits helper are required")
    requested = torch.device(device)
    actual = next(model.parameters()).device
    if (requested.type not in ("cpu", "cuda") or requested.type != actual.type
            or (requested.type == "cuda" and requested.index is not None
                and requested.index != actual.index)):
        raise ValueError("resolved CPU or CUDA device must match the loaded model")
    # Keep the SDK adapter's precision aliases. It never runs Hecate in fp16.
    precision = str(precision).lower()
    if precision in ("default", "fp16"):
        precision = "fp32"
    if precision not in ("fp32", "bf16") or (precision == "bf16" and actual.type != "cuda"):
        raise ValueError("use fp32 on CPU or fp32/bf16 on CUDA")

    # kernel passes its device to both Tensor.to and torch.autocast. The
    # latter needs the bare backend name, so scope indexed CUDA placement.
    args = SimpleNamespace(device=actual.type, precision=precision)
    placement = torch.cuda.device(actual) if actual.type == "cuda" else nullcontext()
    with placement:
        window, evaluate = kernel(job, model, shared, args)
        image, volume, stats = _collect(job, array, window, evaluate)
    stats.update(precision=precision, device=str(actual))
    return image, volume, stats
