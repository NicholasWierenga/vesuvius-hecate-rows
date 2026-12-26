"""Plan the six additional Hecate Rows jobs. Only --run starts one worker."""
import argparse
import ctypes
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
from typing import NamedTuple


class Field(NamedTuple):
    array: str
    shape: tuple[int, int, int]
    pitch: str
    reverse: bool
    batch: int
    stored: int
    order: str
    seconds: tuple[int, int, int]


FIELDS = {
    "whole": Field("coarse.zarr", (21, 3671, 5308), "9.604", True, 8, 1205, "PSD", (1000, 900, 900)),
    "strip": Field("fine.zarr", (109, 1024, 15827), "2.399", False, 2, 921, "SDP", (360, 360, 500)),
}
JOBS = {f"{case}-{m}": (case, m) for case, field in FIELDS.items() for m in field.order}
PINS = {
    "stream_core.py": "dc5fb41f4b83d4b801dd6c3d476c16ca60542b8fd050df6b175502452ad04228",
    "hecate_rows.py": "b56c664b24b613bb0a9010aecd8be390ce586f68d3f9048b285d8b0d37867b41",
    "bench/monitor.py": "64166bf51fc96f74274979cfc8946d7d87ba87cbdef47d408f95035e3efd0450",
    "bench/compare.py": "07392ad8b243554032ae5d212e09af412ed2a9b92f61b564c6264b5a7172b42b",
    "bench/worker.py": "a185a738d4e25b807d3c0f5287fc826cd4f62774239a5600069abafbf1035b0b",
    "bench/launch.py": "ecaf5c14bac291ebe979dce5386b560949e2c06ac241622bff76d0a7fd588224",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify(root, field):
    """Check the layout and hash each present file with its numeric address."""
    z, y, x = field.shape
    rows = range((y + 127) // 128)
    columns = range((x + 127) // 128)
    dirs = {"0", *(f"0/{r}" for r in rows)}
    keys = [".zarray", *(f"0/{r}/{c}" for r in rows for c in columns)]
    meta = dict(zarr_format=2, shape=field.shape, chunks=[z, 128, 128], dtype="|u1",
                order="C", compressor=None, filters=None, fill_value=0, dimension_separator="/")
    header = (json.dumps(meta, sort_keys=True, separators=(",", ":")) + "\n").encode("ascii")
    files = set()

    def visit(folder):
        require(not folder.is_symlink() and not folder.is_junction(), "linked input directory")
        for path in folder.iterdir():
            key = path.relative_to(root).as_posix()
            if key in dirs:
                visit(path)
            else:
                require(not path.is_symlink() and path.is_file(), "unexpected input object")
                files.add(key)

    visit(root)
    require(".zarray" in files and files.issubset(keys) and len(files) == 1 + field.stored,
            "wrong input names or count")
    digest = hashlib.sha256()
    for key in keys:
        if key not in files:
            continue
        path = root / key
        if key == ".zarray":
            require(path.stat().st_size == len(header) and path.read_bytes() == header, "wrong header")
        else:
            require(path.stat().st_size == z * 128 * 128, "wrong input chunk length")
        with path.open("rb") as stream:
            sha = hashlib.file_digest(stream, "sha256").hexdigest()
        digest.update(f"{key}\n{sha}\n".encode("ascii"))
    return digest.hexdigest()


def worker_args(field, method, src, dest):
    return [method, src, dest / "bundle", field.pitch, str(int(field.reverse)), str(field.batch),
            "bf16", dest / "stats.json"]


def power():
    status = (ctypes.c_ubyte * 12)()
    require(ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)) and status[0] == 1,
            "external power required")


def check_export(profile, field):
    (image, _, attrs), shape, _, count = profile
    pitch = float(field.pitch)
    depth, span, stride, name = ((16, [3, 19], 32, "9.6") if field.reverse
                                 else (64, [23, 85], 128, "2.4"))
    expected = dict(checkpoint=f"hecate_{name}um.pth", sampling_um=pitch, shape_yx=list(shape[1:]),
                    reverse_z=field.reverse, central_depth=depth, precision="bf16", stride=stride,
                    probabilities="uint8 = round(255 * probability); no min-max scaling")
    volume = dict(expected, axes=list("zyx"), spacing_um=[pitch] * 3, z_order="same as input",
                  evaluated_z_interval=span, outside_evaluated_z="zero; not evaluated",
                  background="empty CT columns zeroed; no intensity threshold")
    require(shape == field.shape and image == expected and attrs == volume and count > 0,
            "unexpected export")
    return count


def run(args):
    require(os.name == "nt", "measured runs require Windows")
    import psutil
    proc = psutil.Process()
    available = proc.cpu_affinity()
    ids = os.environ.get("HECATE_ROWS_CORES")
    cores = list(map(int, ids.split(","))) if ids else available[:3]
    require(1 <= len(cores) <= 3 and len(set(cores)) == len(cores) and set(cores) <= set(available),
            "choose one to three permitted logical CPUs")
    proc.cpu_affinity(cores)
    power()
    case, method = JOBS[args.run]
    field = FIELDS[case]
    src, out = args.inputs.resolve() / field.array, args.jobs.resolve()
    dest = out / args.run
    require(out.is_dir() and not out.is_relative_to(args.inputs.resolve()) and not os.path.lexists(dest),
            "use a fresh destination outside the input tree")
    require(Path("temp/cache").is_dir(), "prepare temp/cache first")
    start = time.perf_counter()
    identity = verify(src, field)
    elapsed = time.perf_counter() - start
    require(identity == args.expect, "input identity changed")
    sys.path.insert(0, str(Path("bench").resolve()))
    import launch
    from compare import profile
    require(launch.PYTHON.is_file(), "set HECATE_ROWS_PYTHON")
    index = field.order.index(method)
    reference = field.order[0] if index else None
    for earlier in field.order[:index]:
        other = out / f"{case}-{earlier}"
        job = launch.get(other / "job.json")
        require(launch.get(other / "monitor.json")["exit"] == 0 and job["ok"] is True
                and job["addressed"] == identity and job["method"] == earlier, "prior job failed")
    require(shutil.disk_usage(out).free >= 12 * 2**30, "need 12 GiB free disk")
    power()
    dest.mkdir()
    cmd = [launch.PYTHON, "-B", "-u", Path("bench/worker.py").resolve(),
           *worker_args(field, method, src, dest)]
    begin = datetime.now(timezone.utc).isoformat()
    monitor = launch.measure(cmd, dest, dest / "tmp", dest / "log.txt", launch.ENV,
                             timeout=field.seconds[index])
    launch.write(dest / "monitor.json", monitor)
    require(monitor["exit"] == 0 and not monitor.get("stopped")
            and monitor["peak_tree_bytes"] <= 23 * 2**29, "worker stopped or exceeded RAM limit")
    stats = launch.get(dest / "stats.json")
    require(stats["peak_reserved"] <= 12 * 2**30 and stats["mode"] == method
            and stats["batch"] == field.batch and stats["precision"] == "bf16", "worker checks failed")
    power()
    start = time.perf_counter()
    bundle = dest / "bundle"
    count = check_export(profile(bundle), field)
    size = sum(p.stat().st_size for p in bundle.rglob("*") if p.is_file())
    if reference:
        result = launch.compare(out / f"{case}-{reference}" / "bundle", bundle)
        launch.write(dest / "compare.json", result)
        require(result["ok"] and result["nonempty_arrays"] == [2, 2]
                and result["file_digest_mismatches"] == 0, "product comparison failed")
    launch.write(dest / "job.json", dict(ok=True, begin_utc=begin, shape=field.shape, method=method,
                 pitch=float(field.pitch), reverse=field.reverse, addressed=identity, input_check_s=elapsed,
                 output_processing_s=time.perf_counter() - start, output_bytes=size, stored_chunks=count,
                 reference=reference))
    print(args.run, "compared to " + reference if reference else "reference created")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check", action="store_true", help="inspect both prepared inputs only")
    action.add_argument("--run", choices=JOBS, help="start one Windows GPU job")
    parser.add_argument("--expect", help="independently verified local SHA-256 for this field")
    parser.add_argument("--inputs", type=Path, default=Path("../field-inputs"))
    parser.add_argument("--jobs", type=Path, default=Path("../field-jobs"))
    args = parser.parse_args()
    if bool(args.run) != bool(args.expect):
        parser.error("use --run and --expect together")
    if args.expect and (len(args.expect) != 64 or set(args.expect) - set("0123456789abcdef")):
        parser.error("expected a lowercase SHA-256 digest")
    for name, pin in PINS.items():
        require(hashlib.sha256(Path(name).read_bytes()).hexdigest() == pin, "unexpected code " + name)
    if args.run:
        run(args)
    elif args.check:
        print(json.dumps({k: verify(args.inputs / f.array, f) for k, f in FIELDS.items()}))
    else:
        print("job      input        pitch_um  reverse  batch  precision  reference")
        for job, (case, method) in JOBS.items():
            field = FIELDS[case]
            _, src, _, pitch, rev, batch, prec, _ = worker_args(field, method, Path(field.array), Path(job))
            ref = field.order[0] if method != field.order[0] else "-"
            print(f"{job:8} {str(src):12} {pitch:9} {rev:8} {batch:6} {prec:10} {ref}")


if __name__ == "__main__":
    main()
