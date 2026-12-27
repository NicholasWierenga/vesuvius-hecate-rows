"""Request both Hecate products at rectangular regions of the original patch grid."""
import numpy as np
from grid import counts, groups, validate_boxes
from tiles import TileReader
from stream_core import quantized


def positive(n, label):
    if type(n) is not int or n < 1:
        raise ValueError(f"expected a positive integer for {label}")
    return n


def buffers(plan, boxes, cache_bytes):
    """Major retained arrays and selected temporaries in bytes, excluding the backend and model."""
    validate_boxes(plan, boxes)
    for n in plan.shape:
        positive(n, "shape")
    p, d = plan.side, plan.depth
    positive(plan.batch, "batch")
    positive(plan.step, "stride")
    sites = sum((x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in boxes)
    active_z = plan.span[1] - plan.span[0]
    return {
        "sum_bytes": 4 * (active_z + 2) * sites,
        "result_bytes": (1 + plan.shape[0]) * sites,
        "cache_bytes": positive(cache_bytes, "cache_bytes"),
        "transient_selected_tile_allowance": cache_bytes,
        "batch_buffers": plan.batch * p * p * (10 * d + 4),
        "quantize": 6 * (active_z + 2) * min(sites, 256 * 256),
    }


def guard(plan, boxes, cache_bytes, array_mib):
    sizes = buffers(plan, boxes, cache_bytes)
    if sum(sizes.values()) > positive(array_mib, "array_mib") * 2**20:
        raise ValueError(f"major array budget would be exceeded: {sizes}")
    return sizes


def check_heads(active, p, d, flat, deep):
    if (not isinstance(flat, np.ndarray) or not isinstance(deep, np.ndarray)
            or flat.shape != (active, p, p) or deep.shape != (active, d, p, p)
            or flat.dtype != np.float32 or deep.dtype != np.float32):
        raise ValueError("unexpected weighted head arrays")


def _place(sums, box, y, x, window, flat, deep, index, margin):
    """Visit each patch intersection in its original accumulation order."""
    x0, y0, x1, y1 = box
    top, left = max(y, y0), max(x, x0)
    bottom, right = min(y + window.shape[0], y1), min(x + window.shape[1], x1)
    if bottom <= top or right <= left:
        raise ValueError("inconsistent patch schedule")
    block = sums[:, top-y0:bottom-y0, left-x0:right-x0]
    sy, sx = slice(top-y, bottom-y), slice(left-x, right-x)
    block[0] += window[sy, sx]
    if index is not None:
        block[1] += flat[index, sy, sx]
        block[2:] += deep[index, margin:margin + sums.shape[0] - 2, sy, sx]


def _finish(a, plan):
    _, h, w = a.shape
    image = np.empty((h, w), np.uint8)
    volume = np.zeros((plan.shape[0], h, w), np.uint8)
    start, stop = plan.span
    result = volume[start:stop]
    if plan.reverse:
        result = result[::-1]
    # Quantize bounded pieces exactly as in the row implementation.
    for y in range(0, h, 256):
        for x in range(0, w, 256):
            sy, sx = slice(y, y+256), slice(x, x+256)
            part = a[:, sy, sx]
            if not (part[0] > 0).all():
                raise FloatingPointError("missing weight")
            quantized(part[1], part[0], image[sy, sx])
            quantized(part[2:], part[0], result[:, sy, sx])
    return image, volume


def predict(plan, volume, boxes, window, evaluate, *, cache_bytes=64*2**20, array_mib=2048):
    """Compute native, half-open (x0,y0,x1,y1) requests, in order, including repeats.

    Use the same evaluate callback and weighted float32 heads as run_rows.
    The model must be stateless across calls. Cropping must never change the global
    patch origins, nominal batches, active slot ordering, weights or denominators.
    Only trusted, complete and stationary parents are supported.
    """
    budget = guard(plan, boxes, cache_bytes, array_mib)
    p, d = plan.side, plan.depth
    if (not isinstance(window, np.ndarray) or window.shape != (p, p)
            or window.dtype != np.float32 or not np.isfinite(window).all() or not (window > 0).all()):
        raise ValueError("invalid blend window")
    if not callable(evaluate):
        raise ValueError("expected an evaluator")
    reader = TileReader(plan, volume, cache_bytes=cache_bytes)
    depth = plan.span[1] - plan.span[0]
    sums = [np.zeros((depth+2, b-y, r-x), np.float32) for x, y, r, b in boxes]
    raw = np.empty((plan.batch, d, p, p), np.uint8)
    nominal_origins, nominal_groups = counts(plan)
    summary = dict(parent_patches=nominal_origins, parent_groups=nominal_groups, boxes=len(boxes),
                   planned_arrays=budget, touched_groups=0, touched_patches=0, direct_patches=0,
                   companion_patches=0, active_direct=0, evaluated_patches=0, calls=0)
    previous = -1
    for rank, batch, recipients in groups(plan, boxes):
        if (rank <= previous or rank >= nominal_groups or len(batch) != len(recipients)
                or not 0 < len(batch) <= plan.batch or not any(recipients)):
            raise ValueError("invalid global group")
        previous = rank
        active, slots, n_needed = [], [], 0
        for (y, x), ids in zip(batch, recipients, strict=True):
            if reader.copy(y, x, raw[len(active)]):
                slots.append(len(active))
                active.append((y, x))
                if ids:
                    n_needed += 1
            else:
                slots.append(None)
        # Companions affect batch shape and may affect floating point dispatch.
        # If every contributing patch is blank there is no result to consume.
        flat = deep = None
        if n_needed:
            flat, deep = evaluate(tuple(active), raw[:len(active)])
            check_heads(len(active), p, d, flat, deep)
            summary["calls"] += 1
            summary["evaluated_patches"] += len(active)
        for (y, x), ids, slot in zip(batch, recipients, slots, strict=True):
            for k in ids:
                _place(sums[k], boxes[k], y, x, window, flat, deep, slot, plan.margin)
        del flat, deep
        summary["active_direct"] += n_needed
        summary["touched_groups"] += 1
        summary["touched_patches"] += len(batch)
        summary["direct_patches"] += sum(bool(i) for i in recipients)
    summary["companion_patches"] = summary["touched_patches"] - summary["direct_patches"]
    summary["input"] = reader.stats()
    return [_finish(a, plan) for a in sums], summary
