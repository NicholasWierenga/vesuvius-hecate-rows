# SPDX-License-Identifier: MIT
"""Build a single-direction Ink SDK result in memory.

The injected adapter inherits HecateAdapter.to_maps. The outer SDK runner
converts maps and writes the one output group plus its array and receipt.
No adapter scratch store is needed. No I/O is performed here.
"""


def volume_metadata(shape, pitch, reverse, stride, checkpoint, precision):
    """Build only the SDK volume fields from the Rows descriptor in memory."""
    from pathlib import Path
    from types import SimpleNamespace

    from hecate_rows import describe
    from stream_core import Plan

    job = Plan(tuple(shape), float(pitch), reverse=reverse, stride=stride)
    args = SimpleNamespace(checkpoint=Path(str(checkpoint)), precision=precision)
    _, fields = describe(job, args)
    # Rows records the supplied spacing. SDK groups require the model pitch.
    return dict(axes=fields["axes"], spacing_um=[job.nominal] * 3,
                z_order=fields["z_order"],
                evaluated_z_interval=fields["evaluated_z_interval"],
                outside_evaluated_z=fields["outside_evaluated_z"],
                probabilities=fields["probabilities"], background=fields["background"])


def build_output(prepared, profile, ctx, map_u8, volume_u8, *, model, checkpoint,
                 device_name, precision, runtime_seconds, reverse, stats=None):
    """Package already quantised, native-indexed heads from single_direction.

    The caller supplies the verified checkpoint and effective inference settings.
    reverse describes model evaluation. Never flip the returned volume again.
    """
    from math import isfinite

    import numpy as np
    from ink_sdk.adapters.base import stats as score_statistics
    from ink_sdk.contracts import RawOutput
    from ink_sdk.errors import ValidationError
    from ink_sdk.runner import _orientation_check

    def require(ok, message):
        if not ok:
            raise ValidationError(message)

    require(type(reverse) is bool and ctx.output_3d is True,
            "Rows requires a paired, single-direction request")
    direction = "reverse" if reverse else "forward"
    require(profile.execution.direction == direction,
            "Rows result direction does not match the profile")
    applied = _orientation_check(ctx, profile).get("applied_primary")
    require((ctx.primary or applied or profile.output.primary) == direction,
            "the selected map must use the same direction as the depth output")
    require(precision in ("fp32", "bf16") and
            (precision != "bf16" or device_name.startswith("cuda")),
            "invalid effective Hecate precision or device")
    require(isfinite(runtime_seconds) and runtime_seconds >= 0,
            "invalid elapsed time for paired computation")

    source = prepared.array
    for array in (source, map_u8, volume_u8):
        require(isinstance(array, np.ndarray) and array.dtype == np.uint8
                and not np.ma.isMaskedArray(array), "expected unmasked uint8 arrays")
    require(source.ndim == 3 and min(source.shape) > 0 and
            map_u8.shape == source.shape[1:] and volume_u8.shape == source.shape,
            "expected an aligned YX map and a full native ZYX volume")

    patch = tuple(model.patch_size)
    pitch = float(getattr(model, "sampling_um", profile.input.scale_um))
    trim = int(getattr(model, "margin", 0))
    require((pitch, patch, trim) in ((2.4, (64, 256, 256), 1), (9.6, (16, 64, 64), 0)),
            "unexpected Hecate patch, sampling or depth margin")
    depth, side, _ = patch
    spare = source.shape[0] - depth
    require(spare >= 0, "source depth is too short for the model")
    begin = (spare + int(reverse)) // 2
    lo, hi = begin + trim, begin + depth - trim
    require(not volume_u8[:lo].any() and not volume_u8[hi:].any(),
            "unevaluated depth scores must be zero")

    attrs = volume_metadata(source.shape, pitch, reverse, profile.input.stride,
                            checkpoint, precision)
    require(attrs["evaluated_z_interval"] == [lo, hi], "Rows depth interval changed")
    scale = 255.0
    quantisation = dict(source_dtype="uint8", levels=255, scale=scale, display_rescale=False)
    scores = map_u8.astype(np.float32)
    np.divide(scores, scale, out=scores)

    # Keep the SDK's original map validity convention across the entire render.
    valid = np.any(source, axis=0)
    stride = profile.input.stride or side // 2
    require(stats is None or type(stats) is dict, "invalid Rows counters")
    details = {} if stats is None else stats.copy()
    if "evaluated_z_interval" in details:
        require(details["evaluated_z_interval"] == [lo, hi], "inconsistent evaluated depths")
    for key, value in (("reverse", reverse), ("stride", stride),
                       ("precision", precision)):
        if key in details:
            require(details[key] == value, "inconsistent Rows setting: " + key)

    # SDK device names may leave the index implicit. The compute path records
    # the actual model placement (for example cuda:0 rather than cuda).
    if "device" in details:
        reported = details["device"]
        require(reported == device_name or (
            device_name == "cuda" and type(reported) is str
            and reported.startswith("cuda:") and reported[5:].isdecimal()
        ), "inconsistent Rows device")

    # Only the adapter can attest which provider and helper it authenticated.
    # Its supplied digests travel with the counters, never in the Zarr group.
    provenance = dict(backend="rows", direction_3d=direction, stats=details)
    receipt = dict(
        adapter="hecate", checkpoint=str(checkpoint), device=device_name,
        sampling_um=pitch, divisor=float(model.divisor), patch_size_zyx=list(patch),
        stride=stride, direction=direction, precision=precision,
        runtime_seconds=round(float(runtime_seconds), 2),
        statistics={direction: score_statistics(scores)},
        non_claims=[
            "A high score alone cannot confirm ink or transcribe a mark.",
            "The experimental depth estimates do not delineate sheet boundaries.",
        ],
        hecate_rows=provenance,
    )
    return RawOutput(maps={direction: scores}, quantisation=quantisation, valid=valid,
                     volume=volume_u8, volume_attrs=attrs, receipt=receipt)
