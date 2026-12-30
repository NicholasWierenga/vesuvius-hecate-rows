"""Single-direction paired inference plug-in for the pinned ink-sdk runner."""

from __future__ import annotations

import math
import re
from dataclasses import replace
from pathlib import Path
from time import perf_counter

from ink_sdk import runner
from ink_sdk.adapters.base import batch_size, resolve_device
from ink_sdk.adapters.hecate import HecateAdapter
from ink_sdk.contracts import Issue, PreparedInput, RawOutput, RunContext, Segment
from ink_sdk.errors import IncompatibleScaleError, ValidationError
from ink_sdk.profiles import ModelProfile


def _execution(profile: ModelProfile, ctx: RunContext) -> tuple[str, str]:
    """Resolve auto once for both the loader and the paired kernel."""
    import torch

    device = resolve_device(ctx.device, torch)
    if device not in {"cpu", "cuda"}:
        match = re.fullmatch(r"cuda:(0|[1-9][0-9]*)", device)
        if not match or int(match[1]) >= torch.cuda.device_count():
            raise ValidationError(f"Rows needs CPU or an available CUDA device, got {device!r}")

    # SDK Hecate treats fp16 as an alias for full precision.
    mode = str(ctx.amp or profile.execution.amp).lower()
    if mode in {"fp32", "default", "fp16"}:
        return device, "fp32"
    if mode == "bf16" and device != "cpu":
        return device, "bf16"
    raise ValidationError(f"Unsupported Hecate precision {mode!r} on {device}")


class RowsAdapter(HecateAdapter):
    """Extend SDK preflight and keep the ordinary Hecate map conversion.

    Use infer_rows for publication to a fresh directory. The SDK runner alone
    writes the maps, volume and receipt and applies the liveness policy.
    """

    def __init__(self, helper: Path):
        super().__init__()
        self.helper = Path(helper).absolute()

    def check(
        self, segment: Segment, profile: ModelProfile, ctx: RunContext | None = None
    ) -> list[Issue]:
        """Report SDK issues and reject unsupported requests before preparation."""
        issues = super().check(segment, profile, ctx)
        if ctx is not None:
            from .contract import check_request

            try:
                check_request(profile, ctx)
            except ValidationError as exc:
                issues.append(Issue("error", "rows-request", str(exc)))
        return issues

    def run(
        self, prepared: PreparedInput, profile: ModelProfile, ctx: RunContext
    ) -> RawOutput:
        from .contract import check_prepared

        # Includes the request check, even when called without infer_rows.
        # In particular there must be one direction and both output products.
        check_prepared(profile, ctx, prepared)
        batch = batch_size(profile, ctx)
        device, precision = _execution(profile, ctx)
        models = runner._models_dir(ctx)
        effective = replace(ctx, device=device, models_dir=models)

        from .provider import HELPER_SHA256, PROVIDER_SHA256, load_provider

        # load_provider authenticates both sources and verifies the checkpoint
        # through the SDK. Use the same models directory for its receipt path.
        _, model, shared = load_provider(profile, effective, self.helper)
        spacing = float(model.sampling_um)
        if not math.isfinite(spacing) or spacing <= 0 or not all(
            abs(float(step) / spacing - 1) <= 0.02 for step in prepared.pixel_um
        ):
            raise IncompatibleScaleError(
                f"Prepared spacing {prepared.pixel_um!r} must be within 2% of {spacing:g} um"
            )
        if prepared.array.shape[0] < model.patch_size[0]:
            raise ValidationError("Prepared volume is shallower than the Hecate input window")

        from .compute import single_direction
        from .product import build_output

        reverse = profile.execution.direction == "reverse"
        started = perf_counter()
        flat, depth, stats = single_direction(
            prepared, model, shared,
            reverse=reverse, stride=profile.input.stride, batch_size=batch,
            precision=precision, device=device,
        )
        elapsed = perf_counter() - started
        return build_output(
            prepared, profile, ctx, flat, depth,
            model=model, checkpoint=profile.checkpoint_path(models),
            device_name=device, precision=precision, runtime_seconds=elapsed,
            reverse=reverse,
            stats={
                **stats,
                "batch_size": batch,
                "deterministic_requested": ctx.deterministic,
                "provider_sha256": PROVIDER_SHA256,
                "helper_sha256": HELPER_SHA256,
            },
        )
