"""Load the SDK's released Hecate model and the separately supplied Rows helper.

The caller resolves the SDK device and models directory once. The SDK and
checkpoint tree must be trusted and stationary, since the vendor's mmap loader
reopens the verified checkpoint by name. The source modules run from the exact
bytes checked here, without consulting bytecode caches or changing sys.modules.
"""

from __future__ import annotations

import hashlib
import os
import stat
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

from ink_sdk.errors import MissingDependencyError, ModelIntegrityError, ValidationError

if TYPE_CHECKING:
    from ink_sdk.contracts import RunContext
    from ink_sdk.profiles import ModelProfile
    from torch.nn import Module

# hecate_rows.PIN in the public Rows release 8eb3e859.
HELPER_SHA256 = "b01468876bf3c528a6c633dc358379130bb8a9686a1044084339a2a6c4d2f4ad"
PROVIDER_SHA256 = "c232c18a1a86cfb91257a00db13288202bb8ae33732ba26f7291a9b8adb8da59"
# sampling in micrometres, patch ZYX, depth margin, XY stride, divisor
_GEOMETRY = {
    "fa2de3827ebd247ff2d33df1b6f899ea79d5269036cf16765997c62f0e9988c7":
        (2.4, (64, 256, 256), 1, 4, 200.0),
    "809f4f10f7cb7afa19b4bee0f7d2ab31edd7e11b664f9f210cc9c17f22fcfe5d":
        (9.6, (16, 64, 64), 0, 1, 255.0),
}


def _checked_source(path: Path, length: int, digest: str) -> bytes:
    """Reject links and special files. Bound the read even if the file changes."""
    try:
        before = path.lstat()
        if (not stat.S_ISREG(before.st_mode)
                or getattr(before, "st_file_attributes", 0) & 0x400  # Windows reparse point
                or before.st_size != length):
            raise ModelIntegrityError(f"Expected a regular pinned source file at {path}")
        flags = os.O_RDONLY | getattr(os, "O_BINARY", 0)
        flags |= getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        with os.fdopen(os.open(path, flags), "rb") as stream:
            opened = os.fstat(stream.fileno())
            if not stat.S_ISREG(opened.st_mode) or not os.path.samestat(before, opened):
                raise ModelIntegrityError(f"Source changed while opening {path}")
            payload = stream.read(length + 1)
    except OSError as exc:
        raise ModelIntegrityError(f"Cannot read pinned source {path}") from exc
    if len(payload) != length or hashlib.sha256(payload).hexdigest() != digest:
        raise ModelIntegrityError(f"Unexpected SHA-256 for {path.name}")
    return payload


def _helper_bytes(path: Path) -> bytes:
    if not path.is_absolute() or path.name != "hecate_shared_output.py":
        raise ValidationError("Provide the absolute path to hecate_shared_output.py")
    return _checked_source(path, 9369, HELPER_SHA256)


def check_helper(helper: str | Path) -> None:
    """Preflight only. Loading always rechecks the bytes it will execute."""
    _helper_bytes(Path(helper))


def _module(path: Path, source: bytes) -> ModuleType:
    module = ModuleType(f"_sdkrows_{path.stem}")
    module.__file__ = str(path)
    program = compile(source, module.__file__, "exec", dont_inherit=True)
    exec(program, vars(module))
    return module


def _stamp(path: Path) -> tuple[int, ...]:
    info = path.stat()
    if not stat.S_ISREG(info.st_mode):
        raise ModelIntegrityError("Hecate checkpoint must be a regular file")
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def load_provider(
    profile: ModelProfile, ctx: RunContext, helper: str | Path
) -> tuple[ModuleType, Module, ModuleType]:
    """Return the pinned provider, evaluated network and shared-feature helper."""
    if profile.adapter != "hecate":
        raise ValidationError("Expected an SDK Hecate profile")
    digest = profile.checkpoint.sha256
    if digest not in _GEOMETRY:
        raise ModelIntegrityError("Rows accepts only the two released Hecate checkpoints")
    if ctx.models_dir is None or not ctx.device or ctx.device == "auto":
        raise ValidationError("Resolve the SDK models directory and device before loading")

    helper_path = Path(helper)
    helper_source = _helper_bytes(helper_path)
    from ink_sdk import _vendor

    if not _vendor.__file__:
        raise ModelIntegrityError("The SDK must supply a local vendor package")
    vendor_path = Path(_vendor.__file__).with_name("hecate.py")
    vendor_source = _checked_source(vendor_path, 22462, PROVIDER_SHA256)

    try:
        import torch
    except ImportError as exc:
        raise MissingDependencyError("Hecate Rows requires torch") from exc
    try:
        device = torch.device(ctx.device)
    except (TypeError, RuntimeError, ValueError) as exc:
        raise ValidationError("Invalid SDK device for Hecate Rows") from exc
    if device.type not in {"cpu", "cuda"}:
        raise ValidationError("Hecate Rows supports CPU and CUDA only")

    checkpoint = profile.checkpoint_path(ctx.models_dir)
    try:
        original = _stamp(checkpoint)
        verified = profile.verify_checkpoint(ctx.models_dir)
        if (verified != checkpoint or profile.checkpoint.sha256 != digest
                or _stamp(verified) != original):
            raise ModelIntegrityError("Hecate checkpoint changed during verification")
        provider = _module(vendor_path, vendor_source)
        shared = _module(helper_path, helper_source)
        model = provider.load_model(str(verified), device)
        if _stamp(verified) != original:
            raise ModelIntegrityError("Hecate checkpoint changed during loading")
    except OSError as exc:
        raise ModelIntegrityError(f"Cannot read Hecate checkpoint {checkpoint}") from exc

    actual = (model.sampling_um, tuple(model.patch_size), model.margin,
              model.xy_stride, model.divisor)
    if actual != _GEOMETRY[digest] or model.training:
        raise ModelIntegrityError("Loaded Hecate model does not match the pinned geometry or mode")
    return provider, model, shared
