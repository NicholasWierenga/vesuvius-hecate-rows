# SPDX-License-Identifier: MIT
"""Preflight for paired Rows in the pinned Ink SDK runner.

These checks do not open inputs, load weights or change execution settings.
An SDK profile names an asset. Its declarations do not grant data rights.
The SDK runner retains the original IDs, overlap lookup and liveness policy.
"""

from __future__ import annotations

import math
import re
from numbers import Real

import numpy as np

from ink_sdk.contracts import PreparedInput, RunContext, ScalePlan
from ink_sdk.errors import ValidationError
from ink_sdk.io import validate_uint8_zyx
from ink_sdk.prepare import plan_scale
from ink_sdk.profiles import ModelProfile
from ink_sdk.runner import _orientation_check


_SOURCE = "scrollprize/hecate"
_REVISION = "9cb86e500e944b11a06a7020403cde5dffb5bcb2"
# Loader checks actual checkpoint bytes and model geometry independently.
_GEOMETRY = {2.4: (64, 256, 200), 9.6: (16, 64, 255)}


def _positive(value) -> bool:
    return (isinstance(value, Real) and not isinstance(value, bool)
            and math.isfinite(value) and value > 0)


def _check_profile(profile: ModelProfile) -> None:
    spec = profile.input
    if (profile.adapter != "hecate" or profile.family != "surface-volume-3d2d"
            or spec.family != profile.family or spec.kind != "surface-volume"
            or not profile.id.strip()):
        raise ValidationError("Rows needs a named Hecate surface-volume profile")
    source = profile.source
    if (source.repo != _SOURCE or source.upstream != _SOURCE
            or source.revision != _REVISION or source.upstream_revision != _REVISION
            or source.license.strip().lower() != "mit"):
        raise ValidationError("Rows requires the official MIT Hecate source at 9cb86e5")

    geometry = _GEOMETRY.get(spec.scale_um)
    if geometry is None or not _positive(spec.scale_tolerance_um):
        raise ValidationError("Hecate requires a 2.4 or 9.6 um profile with finite tolerance")
    depth, side, divisor = geometry
    if (spec.depth, spec.tile, spec.divisor) != geometry:
        raise ValidationError(f"Expected depth {depth}, tile {side} and divisor {divisor}")
    if (spec.normalization != f"divide-{divisor}-no-clip" or spec.clip is not None
            or spec.min_valid_ratio != 0 or profile.execution.tta is not False
            or profile.execution.blend != "hann"):
        raise ValidationError("Unsupported Hecate normalization, mask, TTA or blend")
    if spec.stride is not None and (type(spec.stride) is not int or not 1 <= spec.stride <= side):
        raise ValidationError(f"Stride must be an integer between 1 and {side}")


def _check_direction(profile: ModelProfile, ctx: RunContext) -> None:
    direction = profile.execution.direction
    if direction == "both":
        raise ValidationError("Rows refuses 'both'. Request one forward or reverse map and volume")
    if direction not in ("forward", "reverse"):
        raise ValidationError("Rows requires one forward or reverse direction")
    if ctx.primary is not None and ctx.primary not in ("forward", "reverse"):
        raise ValidationError("The primary must name the single requested map")

    # Use the same report precedence as the pinned runner, before prediction.
    report = ctx.orient_report
    if report is not None and (not isinstance(report, dict) or any(
            key in report and not isinstance(report[key], dict) for key in ("sheet_side", "stack"))):
        raise ValidationError("Invalid SDK orientation report")
    applied = _orientation_check(ctx, profile).get("applied_primary")
    primary = ctx.primary or applied or profile.output.primary
    if primary != direction:
        raise ValidationError(f"Effective primary {primary!r} conflicts with direction {direction!r}")


def _check_region(ctx: RunContext) -> None:
    if ctx.villa_parent_roi is not False or ctx.resample_from_um is not None:
        raise ValidationError("VILLA parent ROI and XY resampling are unavailable to Hecate")
    roi = ctx.roi
    if roi is None:
        return
    if not isinstance(roi, tuple) or len(roi) != 4 or any(type(v) is not int for v in roi):
        raise ValidationError("ROI must be an integer tuple (y0, y1, x0, x1)")
    y0, y1, x0, x1 = roi
    if not (0 <= y0 < y1 and 0 <= x0 < x1):
        raise ValidationError("ROI must have nonnegative origins and positive extent")


def check_request(profile: ModelProfile, ctx: RunContext) -> None:
    """Validate options without selecting a device or changing the SDK context."""
    if not isinstance(profile, ModelProfile) or not isinstance(ctx, RunContext):
        raise ValidationError("Expected a resolved SDK ModelProfile and RunContext")
    if ctx.output_3d is not True or ctx.dry_run is not False:
        raise ValidationError("A paired Rows run requires output_3d=True and dry_run=False")
    if ctx.overwrite is not False:
        raise ValidationError("Rows requires a fresh destination with overwrite=False")
    if type(ctx.deterministic) is not bool or ctx.on_degenerate not in ("warn", "fail"):
        raise ValidationError("Use a boolean deterministic setting and warn or fail for liveness")
    _check_direction(profile, ctx)
    _check_profile(profile)
    _check_region(ctx)

    if not isinstance(ctx.device, str) or not re.fullmatch(
            r"auto|cpu|cuda(?::(?:0|[1-9][0-9]*))?", ctx.device.lower()):
        raise ValidationError("Rows devices are auto, cpu, cuda or cuda:N. MPS is unsupported")
    amp = profile.execution.amp if ctx.amp is None else ctx.amp
    if not isinstance(amp, str) or amp.lower() not in ("default", "fp16", "fp32", "bf16"):
        raise ValidationError("Unsupported SDK Hecate precision")
    if amp.lower() == "bf16" and ctx.device.lower() == "cpu":
        raise ValidationError("Hecate bf16 requires CUDA")
    batch = profile.execution.batch if ctx.batch is None else ctx.batch
    if type(batch) is not int or batch < 1:
        raise ValidationError("Batch size must be a positive integer")


def check_prepared(profile: ModelProfile, ctx: RunContext, prepared: PreparedInput) -> None:
    """Check the SDK-prepared grid and plan without materializing another volume."""
    check_request(profile, ctx)
    if (not isinstance(prepared, PreparedInput) or not isinstance(prepared.array, np.ndarray)
            or np.ma.isMaskedArray(prepared.array)):
        raise ValidationError("Expected an SDK PreparedInput with an unmasked NumPy array")
    volume = prepared.array
    validate_uint8_zyx(volume)
    depth, height, width = volume.shape
    if depth < profile.input.depth or min(height, width) < 1:
        raise ValidationError("Empty surface or insufficient depth for Hecate")
    valid = prepared.valid
    if valid is not None and (not isinstance(valid, np.ndarray) or np.ma.isMaskedArray(valid)
                              or valid.dtype != np.bool_ or valid.shape != (height, width)):
        raise ValidationError("Prepared support must be a boolean YX array")

    plan = prepared.scale_plan
    if not isinstance(plan, ScalePlan) or not _positive(plan.source_um):
        raise ValidationError("Expected a finite positive source scale")
    expected = plan_scale(plan.source_um, profile)
    if (plan.mode != expected.mode or plan.target_um != expected.target_um
            or plan.factors_zyx != expected.factors_zyx or plan.resample_from_um is not None):
        raise ValidationError("Prepared scaling differs from SDK Hecate native or pooling plan")
    spacing = expected.output_pixel_um
    axes = prepared.pixel_um
    if (not isinstance(axes, tuple) or len(axes) != 3
            or any(not _positive(v) or v != spacing for v in axes)
            or abs(spacing / profile.input.scale_um - 1) > .02):
        raise ValidationError("Expected isotropic prepared spacing matching plan and model within 2%")

    origin = (0, 0)
    if ctx.roi is not None:
        y0, y1, x0, x1 = ctx.roi
        origin = (x0, y0)
        if (height, width) != (y1 - y0, x1 - x0):
            raise ValidationError("Prepared YX extent differs from the requested ROI")
    if prepared.roi != ctx.roi or prepared.origin_px != origin:
        raise ValidationError("Prepared ROI or XY origin disagrees with the SDK request")
