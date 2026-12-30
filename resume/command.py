# SPDX-License-Identifier: MIT
"""Resume a paired export from an immutable local uint8 ZYX NPY render.

Run in a fresh interpreter at the trusted checkout root. The pinned provider
must return an evaluation-mode CPU torch.nn.Module with FP32 floating tensors.
Use one writer and keep the render, software, weights and working tree fixed.
"""
import json
import os
from pathlib import Path
import re
import stat
import sys


def _input_identity(path):
    """Bind a stationary local NPY file by type, exact length and all raw bytes.

    Register the entire result. Recompute it before finalizing. File names and
    host metadata only guard this read. The provider validates the array itself.
    """
    import hashlib
    import os
    from pathlib import Path
    import stat

    def stamp(info):
        return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns,
                info.st_nlink, getattr(info, "st_birthtime_ns", None), info.st_ctime_ns)

    def same_open_file(expected, opened):
        # On Windows the path and descriptor can report different ctime
        # semantics. Compare each full stamp with its own later observation.
        # Across APIs use birth time plus the file ID, size, mtime and links.
        if os.name == "nt" and opened[-2] is not None:
            return expected[:-1] == opened[:-1]
        return expected == opened

    def checked(node, directory):
        info = node.lstat()
        kind = stat.S_ISDIR if directory else stat.S_ISREG
        if not kind(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            raise ValueError
        return info

    def snapshot():
        parents = tuple(stamp(checked(p, True))[:2] for p in reversed(path.parents))
        leaf = checked(path, False)
        if not leaf.st_ino or leaf.st_nlink != 1 or leaf.st_size <= 8:
            raise ValueError
        return parents, stamp(leaf)

    def opener(name, flags):
        extra = getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        return os.open(name, flags | extra)

    try:
        path = Path(path)
        if (not path.is_absolute() or path.suffix != ".npy" or ".." in path.parts
                or str(path).startswith(("//", "\\\\"))):
            raise ValueError
        if os.name == "nt" and any(":" in part or part.endswith((".", " "))
                                   or Path(part).is_reserved() for part in path.parts[1:]):
            raise ValueError
        before = snapshot()
        with open(path, "rb", opener=opener) as source:
            first = os.fstat(source.fileno())
            if not stat.S_ISREG(first.st_mode) or not same_open_file(before[1], stamp(first)):
                raise ValueError
            header = source.read(8)
            if (header[:6] != b"\x93NUMPY"
                    or header[6:] not in (b"\x01\0", b"\x02\0", b"\x03\0")):
                raise ValueError
            digest = hashlib.sha256(header)
            size = len(header)
            while size < first.st_size:
                block = source.read(min(1 << 20, first.st_size - size))
                if not block:
                    raise ValueError
                digest.update(block)
                size += len(block)
            if source.read(1) or stamp(os.fstat(source.fileno())) != stamp(first):
                raise ValueError
        if snapshot() != before:
            raise ValueError
        return {"kind": "npy-file-v1", "bytes": size, "sha256": digest.hexdigest()}
    except (OSError, TypeError, ValueError, OverflowError):
        raise ValueError("Use a stable, ordinary local .npy file without links.") from None


def _registration(args, job, identity: dict) -> dict:
    """Describe one fixed CPU calculation in a trusted stationary installation.

    The caller has checked the provider and checkpoint with hecate_rows, scanned
    the full NPY, and configured deterministic execution. No output bytes, path,
    machine ID or execution timestamp participates in the registration.
    """
    import hashlib
    import json
    import math
    import os
    from pathlib import Path
    import re
    import sys
    import zlib

    import hecate_rows
    import numcodecs
    from numcodecs import blosc
    import numpy
    import stream_core
    import torch
    import zarr

    def digest(value):
        return type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None

    shape = [int(n) for n in job.shape]
    if (type(identity) is not dict or set(identity) != {"kind", "bytes", "sha256"}
            or identity["kind"] != "npy-file-v1" or not digest(identity["sha256"])
            or type(identity["bytes"]) is not int or identity["bytes"] <= math.prod(shape)
            or args.array != "0" or args.input.suffix != ".npy"):
        raise ValueError("Expected a complete NPY identity.")
    if (args.device != "cpu" or args.precision != "fp32" or args.array_mib <= 0
            or job != stream_core.Plan(tuple(shape), args.spacing_um, args.reverse,
                                       args.stride, args.batch_size)):
        raise ValueError("Inconsistent CPU export settings.")
    checkpoint = f"hecate_{job.nominal:.1f}um.pth"
    names = ("hecate.py", "hecate_shared_output.py", checkpoint)
    pins = {name: hecate_rows.PIN[name] for name in names}
    if args.checkpoint.name != checkpoint or not all(map(digest, pins.values())):
        raise ValueError("Expected the checked Hecate release and paired helper.")

    threads = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
               "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
               "BLOSC_NTHREADS")
    if (os.environ.get("CUDA_VISIBLE_DEVICES") != ""
            or any(os.environ.get(k) != "1" for k in threads)
            or torch.get_num_threads() != 1 or torch.get_num_interop_threads() != 1
            or blosc.get_nthreads() != 1 or torch.initial_seed() != 0
            or not torch.are_deterministic_algorithms_enabled()
            or torch.is_deterministic_algorithms_warn_only_enabled()
            or torch.is_autocast_enabled("cpu") or torch.get_default_dtype() != torch.float32
            or torch.get_float32_matmul_precision() != "highest"):
        raise ValueError("Expected single-threaded deterministic CPU FP32 execution.")

    root = Path(__file__).resolve().parent.parent
    if (Path(hecate_rows.__file__).resolve() != root / "hecate_rows.py"
            or Path(stream_core.__file__).resolve() != root / "stream_core.py"):
        raise ValueError("Use one trusted source checkout.")
    sources = {}
    for name in ("hecate_rows.py", "stream_core.py", "resume/__init__.py",
                 "resume/command.py", "resume/engine.py", "resume/replay.py",
                 "resume/journal.py", "resume/finalize.py"):
        with (root / name).open("rb") as file:
            sources[name] = hashlib.file_digest(file, "sha256").hexdigest()

    # Resume only on this installation. A dispatch class is not a host ID.
    capability = getattr(getattr(torch.backends, "cpu", None), "get_cpu_capability", None)
    # Bind dispatch and compression overrides without copying environment values.
    keys = ("MKL_CBWR", "MKL_ENABLE_INSTRUCTIONS", "ATEN_CPU_CAPABILITY",
            "ONEDNN_MAX_CPU_ISA", "DNNL_MAX_CPU_ISA", "NPY_DISABLE_CPU_FEATURES",
            "NPY_ENABLE_CPU_FEATURES", "BLOSC_CLEVEL", "BLOSC_SHUFFLE",
            "BLOSC_COMPRESSOR", "BLOSC_BLOCKSIZE", "BLOSC_SPLITMODE")
    config = json.dumps([torch.__config__.show(), [os.environ.get(k) for k in keys]],
                        separators=(",", ":"), ensure_ascii=True).encode("ascii")
    return {
        "format": "hecate-rows-cpu-resume-v1",
        "input": dict(identity), "pins_sha256": pins, "sources_sha256": sources,
        "job": {"shape_zyx": shape, "dtype": "uint8", "spacing_um_hex": float(job.spacing).hex(),
                "reverse_z": job.reverse, "input_z": [job.begin, job.begin + job.depth],
                "evaluated_z": list(job.span), "side": job.side, "stride": job.step,
                "batch_size": job.batch, "array_mib": args.array_mib},
        "execution": {"device": "cpu", "precision": "fp32", "threads": 1, "seed": 0,
                      "deterministic": True, "matmul": "highest", "autocast": False,
                      "scope": "same-machine-and-installation-only",
                      "cpu_capability": capability() if callable(capability) else None,
                      "config_sha256": hashlib.sha256(config).hexdigest()},
        "runtime": {"implementation": sys.implementation.name, "python": sys.version.split()[0],
                    "platform": sys.platform, "byteorder": sys.byteorder,
                    "numpy": numpy.__version__, "torch": str(torch.__version__),
                    "zarr": zarr.__version__, "numcodecs": numcodecs.__version__,
                    "zlib": zlib.ZLIB_RUNTIME_VERSION},
    }


def _checked_input(path, expected=None):
    if expected is not None and (not isinstance(expected, str)
                                 or not re.fullmatch(r"[0-9a-fA-F]{64}", expected)):
        raise ValueError("Expected a complete SHA-256 value.")
    identity = _input_identity(path)
    if expected is not None and identity["sha256"] != expected.lower():
        raise ValueError("Input digest mismatch.")
    return identity


def _arguments(rows, argv):
    p = rows.parser()
    p.description = __doc__
    p.epilog = ("Only CPU, fp32 and the default array selector are supported. "
                "Use the same arguments to continue a stopped job. The output must still be absent.")
    p.add_argument("--work", type=Path, required=True, help="dedicated new or matching journal directory")
    p.add_argument("--input-sha256", metavar="HEX", help="optional expected SHA-256 of the entire NPY file")
    args = p.parse_args(argv)
    flags = [token.partition("=")[0] for token in argv if token.startswith("--")]
    if len(set(flags)) != len(flags):
        p.error("Use each option once.")
    if args.device != "cpu" or args.precision != "fp32":
        p.error("This command requires --device cpu --precision fp32.")
    if args.input.suffix != ".npy" or args.array != "0" or args.array_mib <= 0:
        p.error("Use a .npy render, the default array selector and a positive array budget.")
    if args.input_sha256 is not None and not re.fullmatch(r"[0-9a-fA-F]{64}", args.input_sha256):
        p.error("--input-sha256 expects 64 hexadecimal digits.")
    return args


def _absolute(path):
    if ".." in path.parts or (path.drive and not path.is_absolute()):
        raise ValueError
    path = path.absolute()
    if str(path).startswith(("//", "\\\\")):
        raise ValueError
    if os.name == "nt" and any(":" in p or p.endswith((" ", ".")) or Path(p).is_reserved()
                               for p in path.parts[1:]):
        raise ValueError
    return path


def _plain(path, *, directory=False):
    for node in (*reversed(path.parents), path):
        info = node.lstat()
        kind = stat.S_ISDIR if directory or node != path else stat.S_ISREG
        if not kind(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            raise ValueError
    return path


def _paths(args):
    from .engine import _lock_target, _work_guard
    args.work = _lock_target(_absolute(args.work))
    args.out = _lock_target(_absolute(args.out))
    args.provider = _plain(_absolute(args.provider), directory=True)
    args.input = _plain(_absolute(args.input))
    args.checkpoint = _plain(_absolute(args.checkpoint))
    protected = (args.input, args.checkpoint, args.provider, Path(__file__).parent)
    for target in (args.work, args.out):
        for source in protected:
            canonical = source.resolve(strict=True)
            if target.is_relative_to(canonical) or canonical.is_relative_to(target):
                raise ValueError
    if args.work.is_relative_to(args.out) or args.out.is_relative_to(args.work):
        raise ValueError
    _work_guard(args.work, args.out)


def _check_pins(args, rows):
    files = (args.provider / "hecate.py", args.provider / "hecate_shared_output.py",
             args.checkpoint)
    if args.checkpoint.suffix != ".pth" or args.checkpoint.name not in rows.PIN:
        raise ValueError
    for path in files:
        rows.check_pin(_plain(path), rows.PIN[path.name])


def _cpu():
    import torch
    from numcodecs import blosc
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float32)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True, warn_only=False)
    blosc.set_nthreads(1)


def _model_guard(model):
    import torch
    if not isinstance(model, torch.nn.Module) or any(m.training is not False for m in model.modules()):
        raise ValueError
    for group in (model.parameters(), model.buffers()):
        for tensor in group:
            if (tensor.device.type != "cpu" or tensor.is_complex()
                    or (tensor.is_floating_point() and tensor.dtype != torch.float32)):
                raise ValueError


def main(argv=None):
    # Only this CLI's dedicated process changes its numerical environment.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLOSC_NTHREADS"):
        os.environ[name] = "1"
    reason = "Use the trusted checkout and its documented Python environment."
    try:
        import hecate_rows as rows
        import numpy as np
        args = _arguments(rows, list(sys.argv[1:] if argv is None else argv))
        from .engine import _export
        import zarr
        reason = "Use disjoint local paths, a dedicated journal and an absent output under existing parents."
        _paths(args)
        reason = "Check the complete stable NPY file and any supplied input digest."
        identity = _checked_input(args.input, args.input_sha256)
        reason = "Check the separately installed pinned provider, helper and checkpoint."
        _check_pins(args, rows)
        reason = "Check the single-thread CPU dependencies and pinned provider setup."
        _cpu()
        runtime = rows.provider(args.provider / "hecate.py")
        helper = rows.provider(args.provider / "hecate_shared_output.py")
        reason = "Check uint8 ZYX shape, actual isotropic spacing, checkpoint name, batch and stride."
        volume = runtime.open_volume(args.input, args.array)
        if volume.dtype != np.uint8 or len(volume.shape) != 3:
            raise ValueError
        job = rows.Plan(tuple(volume.shape), args.spacing_um, args.reverse, args.stride, args.batch_size)
        if args.checkpoint.name != f"hecate_{job.nominal:.1f}um.pth":
            raise ValueError
        reason = "The planned major arrays exceed the stated budget. Allow extra space for the runtime."
        if sum(job.payload(rows.block_height(volume, job)).values()) > args.array_mib * 2**20:
            raise ValueError
        reason = "Check the strict CPU FP32 evaluation model and fixed numerical environment."
        model = runtime.load_model(args.checkpoint, args.device)
        _model_guard(model)
        window, evaluate = rows.kernel(job, model, helper, args)
        sidecar, attrs = rows.describe(job, args)
        registration = _registration(args, job, identity)

        def recheck():
            nonlocal reason
            reason = "Identity recheck failed. Abandon this workspace and keep its contents private."
            if _checked_input(args.input, args.input_sha256) != identity:
                raise ValueError
            _check_pins(args, rows)
            _model_guard(model)
            if _registration(args, job, identity) != registration:
                raise ValueError
            reason = "Final verification or publication failed. Keep all artifacts private."

        reason = "Check exclusive access, journal identity, committed strips and free capacity."
        with zarr.config.set({"async.concurrency": 1, "threading.max_workers": 1}):
            result = _export(job, volume, window, evaluate, runtime.write_png, sidecar, attrs,
                             registration, args.work, args.out, before_finalize=recheck)
        reason = "Output may already exist. Check it independently before any further use."
        print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)
        return 0
    except KeyboardInterrupt:
        print("Interrupted. Preserve the journal and check for a completed destination.", file=sys.stderr)
        return 130
    except Exception as error:
        print(f"{reason} ({type(error).__name__})", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
