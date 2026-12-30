"""Private paired adapter for the pinned Ink SDK. No execution on import."""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ink_sdk.contracts import InkResult, RunContext, Segment
    from ink_sdk.profiles import ModelProfile

__all__ = ["infer_rows", "RowsAdapter"]


def __getattr__(name):
    if name == "RowsAdapter":
        from .adapter import RowsAdapter
        return RowsAdapter
    raise AttributeError(name)


def infer_rows(segment: Segment, profile: ModelProfile, ctx: RunContext, *,
               out_dir: Path, helper: Path) -> InkResult:
    """Pass a local surface and a new or empty private output directory.

    The caller controls permissions, trusted immutable inputs and exclusive
    workspace access. Do not consume any failed invocation's output.
    """
    from dataclasses import replace
    from ink_sdk import runner
    from ink_sdk.errors import ValidationError
    from .adapter import RowsAdapter
    from .contract import check_request
    from .provider import check_helper

    check_request(profile, ctx)
    if ctx.overwrite is not False or ctx.dry_run is not False:
        raise ValidationError("Rows requires a fresh run without overwrite")
    if segment.surface_volume is None:
        raise ValidationError("Rows requires a prepared local surface volume")
    if out_dir is None:
        raise ValidationError("out_dir is required for paired delivery")
    source = Path(segment.surface_volume).resolve(strict=True)
    target = Path(out_dir)
    if target.is_symlink() or target.is_junction() or (target.exists() and
                               (not target.is_dir() or any(target.iterdir()))):
        raise ValidationError("use a new or empty private output directory")
    resolved = target.resolve()
    if resolved.is_relative_to(source) or source.is_relative_to(resolved):
        raise ValidationError("keep input and output paths separate")
    if not isinstance(helper, Path):
        raise ValidationError("helper must be a Path to the authenticated paired helper")
    helper = helper.absolute()
    check_helper(helper)
    # The stock runner otherwise creates an unused global temporary workdir.
    # This adapter never writes a workdir copy of the prediction.
    effective = replace(ctx, workdir=target) if ctx.workdir is None else ctx
    return runner.infer(segment, profile, effective, out_dir=target, adapter=RowsAdapter(helper))


