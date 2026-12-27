"""Plan, check, or explicitly run one full PHerc0009B T2 job with the public worker."""
import argparse
from contextlib import redirect_stdout
import ast
import hashlib
import importlib.util
import importlib
import json
import os
from pathlib import Path
import re
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
verify_source = None  # loaded only when an operator supplies a trusted identity
Z, H, W = 109, 14682, 21231
WORKERS = {"S": "bench/worker.py", "C": "carry_case/c_worker.py"}
# Published software at fa786900407bde1db87989c3b08abeade6ad6e79, LF checkout.
PINS = {
    "stream_core.py": "dc5fb41f4b83d4b801dd6c3d476c16ca60542b8fd050df6b175502452ad04228",
    "hecate_rows.py": "b56c664b24b613bb0a9010aecd8be390ce586f68d3f9048b285d8b0d37867b41",
    "bench/compare.py": "07392ad8b243554032ae5d212e09af412ed2a9b92f61b564c6264b5a7172b42b",
    "bench/worker.py": "a185a738d4e25b807d3c0f5287fc826cd4f62774239a5600069abafbf1035b0b",
    "design/carry.py": "7ca24696548ce83485da9bf212f12f4fdd917e44c1e16383e6b524ebac5cbf58",
    "carry_case/c_worker.py": "572a2323f8b2c8ba6a96eec96876d854ffb79db5200621085eeed9d327053db9",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def plan():
    return dict(mode="dry", shape=[Z, H, W], spacing_um=2.401, selected=[22, 86],
                evaluated=[23, 85], stride=128, patch=256, reverse=False, batch=2,
                precision="bf16", windows=18810, groups=9405, input_requests=19090,
                stored=18092, missing=998, source_bytes=32309706752, evaluated_chunks=298468,
                arrays_bytes={"S": 2536364416, "C": 2899146624}, workspace_gib=22,
                reserve_gib=40, min_ram_gib=32, runtime_ram_floor_gib=22, tree_gib=11.5,
                free_vram_gib=12, worker_seconds=5400, workers=WORKERS)


def validate_source(src, expected):
    require(re.fullmatch("[0-9a-f]{64}", expected), "Expected a lowercase SHA-256")
    verifier = verify_source
    if verifier is None:
        require((HERE / "verify_source.py").is_file(), "Install native/verify_source.py")
        import verify_source as verifier
    before = time.monotonic()
    report = verifier.verify(src, expected)
    require(time.monotonic() - before <= 600, "Source verification exceeded 600 s")
    wanted = dict(sha256=expected, present=18092, absent=998, bytes=32309706752, shape=[Z,H,W])
    require(json.dumps(report, sort_keys=True) == json.dumps(wanted, sort_keys=True),
            "Native source or inventory mismatch")
    return report


def plain(path):
    for item in (*reversed(path.parents), path):
        require(not item.is_symlink() and not os.path.isjunction(item), "Linked path is unsupported")


def paths(src, out):
    for p in (src, out):
        require(not str(p).startswith(("//", "\\\\")), "Use local paths")
        absolute = Path(os.path.abspath(p))
        if os.name == "nt":
            import ctypes
            require(re.fullmatch("[A-Za-z]:", absolute.drive)
                    and all(":" not in t and not t.endswith((" ", ".")) for t in absolute.parts[1:])
                    and not absolute.is_reserved()
                    and ctypes.windll.kernel32.GetDriveTypeW(ctypes.c_wchar_p(absolute.anchor)) in (2, 3, 6),
                    "Use direct local paths")
        plain(absolute)
    require(src.is_dir() and out.parent.is_dir() and not os.path.lexists(out),
            "Supply a local input and unused output under an existing directory")
    src, dest = src.resolve(strict=True), out.parent.resolve(strict=True) / out.name
    require(not src.is_relative_to(ROOT) and not ROOT.is_relative_to(src) and
            not dest.is_relative_to(src) and not dest.is_relative_to(ROOT),
            "Keep input, job and software trees separate")
    return src, dest


def check_pin(name, expected):
    path = ROOT / name
    plain(path)
    require(path.is_file(), "Missing " + name)
    with path.open("rb") as f:
        require(hashlib.file_digest(f, "sha256").hexdigest() == expected, "Wrong bytes in " + name)


def companions():
    for name, attrs in (("check_result", ("check",)), ("job_guard", ("preflight", "supervise")),
                        ("verify_source", ("verify",))):
        path = HERE / (name + ".py")
        require(path.is_file() and not path.is_symlink(), "Missing native/" + path.name)
        mod = importlib.import_module(name)
        require(Path(mod.__file__).resolve() == path and all(callable(getattr(mod, a, None)) for a in attrs),
                "Unexpected native helper " + name)


def check_software(method):
    companions()
    require(sys.platform == "win32", "Use Windows x64 for --check or --run. Bare planning and the separate source verifier are portable.")
    require(sys.version_info[:2] == (3, 12) and sys.maxsize > 2**32, "Use 64-bit CPython 3.12")
    # Find the worker-only dependency without initializing the GPU stack.
    require(importlib.util.find_spec("torch") is not None, "Missing dependency torch")
    for name in ("numpy", "PIL.PngImagePlugin", "zarr", "numcodecs.blosc", "psutil"):
        importlib.import_module(name)
    for path, digest in PINS.items():
        if method != "S" or not path.startswith(("design/", "carry_case/")):
            check_pin(path, digest)
    # Read public asset pins from the verified adapter, without importing any provider.
    tree = ast.parse((ROOT / "hecate_rows.py").read_bytes())
    pins, = [ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id == "PIN" for t in node.targets)]
    require((ROOT / "ref/LICENSE").is_file(), "Keep the provider notice in ref/LICENSE")
    for path in ("ref/main/hecate.py", "ref/main/hecate_shared_output.py", "weights/hecate_2.4um.pth"):
        check_pin(path, pins[Path(path).name])


def resources(parent, launch):
    from job_guard import preflight
    preflight(parent, launch)


def dispatch(cmd, dest, timeout, *, peaks=None):
    from job_guard import supervise
    if peaks is not None:
        return supervise(cmd, dest, timeout, peaks=peaks)
    return supervise(cmd, dest, timeout)


def audit(dest, method, src):
    from check_result import check
    return check(ROOT, dest, method, src)


def local_name(value):
    if not value.strip():
        raise argparse.ArgumentTypeError("empty path")
    return Path(value)


def parse(argv):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    actions = p.add_mutually_exclusive_group()
    actions.add_argument("--check", action="store_true", help="read local source and assets without inference")
    actions.add_argument("--run", choices=WORKERS, help="start exactly one CUDA job")
    p.add_argument("--input", type=local_name, help="original bare level-0 array")
    p.add_argument("--out", type=local_name, help="fresh job directory, outside input and checkout")
    p.add_argument("--expect-sha256", help="independently trusted addressed digest")
    p.add_argument("--timeout-seconds", type=int, help="shorten the worker deadline (1 to 5400)")
    p.add_argument("--host-peaks", action="store_true", help="require Windows host memory counters in --run JSON")
    args = p.parse_args(argv)
    keys = [s.partition("=")[0] for s in argv if s.startswith("--")]
    if len(set(keys)) != len(keys):
        p.error("each option can be supplied only once")
    if argv and not (args.check or args.run):
        p.error("use no arguments for a dry plan or specify --check or --run")
    if args.check or args.run:
        if not (args.input and args.out and re.fullmatch("[0-9a-f]{64}", args.expect_sha256 or "")):
            p.error("supply --input, --out and an independent lowercase --expect-sha256")
    if args.timeout_seconds is not None and (not args.run or not 1 <= args.timeout_seconds <= 5400):
        p.error("--timeout-seconds requires --run and a value in 1..5400")
    if args.host_peaks and not args.run:
        p.error("--host-peaks requires --run")
    return args


def execute(args):
    if not args.check and not args.run:
        return plan()
    src, dest = paths(args.input, args.out)
    check_software(args.run)
    validate_source(src, args.expect_sha256)
    resources(dest.parent, bool(args.run))
    if args.check:
        return {"mode": "check", "status": "ok", "gpu_checked": False}
    options = {}
    if getattr(args, "host_peaks", False):
        path = HERE / "host_peaks.py"
        require(path.is_file() and not path.is_symlink(), "Missing native/host_peaks.py")
        import host_peaks
        require(Path(host_peaks.__file__).resolve() == path, "Unexpected host_peaks helper")
        options["peaks"] = host_peaks.HostPeaks()
    dest.mkdir()
    marker = dest / "INCOMPLETE"
    marker.touch(exist_ok=False)
    cmd = [sys.executable, "-I", "-B", "-u", str(ROOT / WORKERS[args.run]), args.run,
           str(src), str(dest / "bundle"), "2.401", "0", "2", "bf16", str(dest / "stats.json")]
    code = dispatch(cmd, dest, args.timeout_seconds or 5400, **options)
    require(type(code) is int and code == 0, f"Worker exited {code}. Keep the job isolated.")
    counters = audit(dest, args.run, src)
    require(type(counters) is dict and set(counters) == {"active","calls","chunk_files","encoded_bytes"}
            and all(type(v) is int and v > 0 for v in counters.values()), "Invalid audit result")
    result = dict(mode=args.run, status="ok", counters=counters)
    if options:
        result["host_peaks"] = options["peaks"].report()
    return result, marker


def main(argv=None):
    args = parse(sys.argv[1:] if argv is None else argv)
    try:
        with redirect_stdout(sys.stderr):
            result = execute(args)
        if args.run:
            result, marker = result
        print(json.dumps(result, allow_nan=False), flush=True)
        if args.run:
            marker.unlink()
        return 0
    except KeyboardInterrupt:
        print("Cancelled. Do not reuse partial results.", file=sys.stderr)
        return 130
    except Exception as error:
        reason = str(error) if isinstance(error, (ValueError, RuntimeError)) else type(error).__name__
        print(f"Native job refused or incomplete: {reason}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
