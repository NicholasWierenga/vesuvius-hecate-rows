"""Plan the two stock Hecate comparisons. Only --run starts one Windows GPU worker."""
import argparse
import ctypes
from datetime import datetime, timezone
import hashlib
from itertools import permutations
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
REPLAY = "1f73a2e6c0340faf8080217adc35e3ac4827e3c3940154caa3b98c3799ab5d1e"
PROVIDER = "c232c18a1a86cfb91257a00db13288202bb8ae33732ba26f7291a9b8adb8da59"
LIMIT = {"strip-M": 810, "whole-M": 1650}
GIB = 1 << 30
METADATA = dict(png_json=True, zarray=True, zattrs=True)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def pin(name, digest):
    path = ROOT / name
    require(path.is_file() and not path.is_symlink()
            and hashlib.sha256(path.read_bytes()).hexdigest() == digest, "unexpected code " + name)


def directory(path):
    path = Path(os.path.abspath(path))
    require(path.is_dir() and path.resolve(strict=True) == path, "use existing unlinked directories")
    return path


def board():
    buf = ctypes.create_unicode_buffer(32768)
    n = ctypes.windll.kernel32.GetSystemDirectoryW(buf, len(buf))
    require(0 < n < len(buf), "system directory unavailable")
    tool = Path(buf.value) / "nvidia-smi.exe"
    require(tool.is_file() and tool.resolve() == tool, "system nvidia-smi required")
    data = subprocess.check_output(
        [str(tool), "--id=0", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"],
        stdin=subprocess.DEVNULL, timeout=3, creationflags=subprocess.CREATE_NO_WINDOW)
    used, free = map(int, data.decode("ascii").strip().split(","))
    return used, free


def preflight(replay, out):
    import psutil
    replay.power()
    require(shutil.disk_usage(out).free >= 16 * GIB, "need 16 GiB free disk")
    used, free = board()
    require(used == 0 and free >= 12288, "need idle GPU 0 and 12 GiB free VRAM")
    require(psutil.virtual_memory().available >= 24 * GIB, "need 24 GiB available RAM")


def check_monitor(mon):
    require(type(mon["exit"]) is int and mon["exit"] == 0 and not mon.get("stopped")
            and type(mon["peak_tree_bytes"]) is int and type(mon["scratch_bytes"]) is int
            and 0 < mon["peak_tree_bytes"] <= 23 * GIB // 2
            and 0 <= mon["scratch_bytes"] <= 16 * GIB, "worker failed or exceeded limits")


def check_stats(stats, field, method):
    require(stats["mode"] == method and stats["batch"] == field.batch and stats["precision"] == "bf16"
            and type(stats["peak_alloc"]) is int and type(stats["peak_reserved"]) is int
            and 0 < stats["peak_alloc"] <= stats["peak_reserved"] <= 12 * GIB, "worker stats failed")
    if method == "M":
        _, h, w = field.shape
        d = 16 if field.reverse else 64
        require(stats["instrumentation"]["blend_mapped_bytes"] == (4*d + 13)*h*w,
                "unexpected cumulative writable mappings")


def exact(report, field):
    z, h, w = field.shape
    png, volume = report["png"], report["volume"]
    tiles = ((h + 255) // 256) * ((w + 255) // 256)
    require(type(report["ok"]) is bool and png["sites"] == h*w and volume["sites"] == z*h*w
            and volume["logical_chunks"] == z*tiles, "incomplete comparison")
    differences = (png["changed"], volume["changed"], volume["one_absent_chunks"],
                   report["file_digest_mismatches"], report["metadata_digest_mismatches"],
                   png["digest_mismatch"], volume["digest_mismatch_chunks"])
    require(all(type(n) is int and n >= 0 for n in differences), "invalid comparison counts")
    return all((report["ok"], report["nonempty_arrays"] == [2, 2], report["metadata_equal"] == METADATA,
                volume["outside_interval_nonzero"] == [0, 0], not any(differences)))


def prior(folder, field, method, identity):
    """Check trusted receipts. A completed M comparison may have found a difference."""
    from compare import document
    directory(folder)
    job = document(folder / "job.json")
    check_monitor(document(folder / "monitor.json"))
    stats = document(folder / "stats.json")
    check_stats(stats, field, method)
    first = field.order[0]
    reference = "S" if method == "M" else (None if method == first else first)
    require(job["addressed"] == identity and job["method"] == method and job["reference"] == reference
            and job["shape"] == list(field.shape) and job["reverse"] is field.reverse
            and job["pitch"] == float(field.pitch) and job["stored_chunks"] > 0
            and job["output_bytes"] > 0, "wrong prior job " + folder.name)
    ok = True
    if reference:
        report = document(folder / "compare.json")
        ok = exact(report, field)
        if not ok:
            require(method == "M" and report["nonempty_arrays"] == [2, 2]
                    and report["metadata_equal"] == METADATA
                    and report["volume"]["outside_interval_nonzero"] == [0, 0]
                    and report["file_digest_mismatches"] > 0, "failed prior job " + folder.name)
    require(job["ok"] is ok, "inconsistent prior job " + folder.name)
    return job, stats


def export(replay, bundle, field):
    from compare import profile
    directory(bundle)
    png = bundle / "image.png"
    require({p.name for p in bundle.iterdir()} == {"image.png", "image.json", "volume.zarr"}
            and png.is_file() and not png.is_symlink() and png.stat().st_size > 0, "incomplete bundle")
    count = replay.check_export(profile(bundle), field)
    return count, sum(p.stat().st_size for p in bundle.rglob("*") if p.is_file())


def run(replay, args):
    require(os.name == "nt", "Windows required")
    import psutil
    proc = psutil.Process()
    ids = os.environ.get("HECATE_ROWS_CORES", "")
    require(re.fullmatch("[0-9]+(,[0-9]+){0,2}", ids), "set HECATE_ROWS_CORES as for S")
    cores = list(map(int, ids.split(",")))
    require(1 <= len(cores) <= 3 and len(set(cores)) == len(cores)
            and set(cores) <= set(proc.cpu_affinity()), "choose the same permitted cores as S")
    proc.cpu_affinity(cores)
    inputs, jobs, out = map(directory, (args.inputs, args.jobs, args.out))
    dest = out / args.run
    require(not any(a.is_relative_to(b) for a, b in permutations((inputs, jobs, out, ROOT), 2))
            and not os.path.lexists(dest), "use separate trees and a fresh job")
    python = Path(os.environ.get("HECATE_ROWS_PYTHON", ""))
    require(python.is_absolute() and python.is_file() and python.samefile(sys.executable),
            "set HECATE_ROWS_PYTHON to this interpreter")
    pin("ref/main/hecate.py", PROVIDER)
    preflight(replay, out)
    import launch
    identity = {"whole": args.whole, "strip": args.strip}
    previous = {name: prior(jobs / name, replay.FIELDS[key], mode, identity[key])
                for name, (key, mode) in replay.JOBS.items()}
    case = args.run.removesuffix("-M")
    field = replay.FIELDS[case]
    if case == "whole":
        prior(out / "strip-M", replay.FIELDS["strip"], "M", args.strip)
    ref = jobs / (case + "-S") / "bundle"
    job, stats_s = previous[case + "-S"]
    require(export(replay, ref, field) == (job["stored_chunks"], job["output_bytes"]),
            "S reference changed")
    src = inputs / field.array
    start = time.perf_counter()
    address = replay.verify(src, field)
    elapsed = time.perf_counter() - start
    require(address == identity[case], "input identity changed")
    preflight(replay, out)
    dest.mkdir()
    cache = dest / "cache"
    cache.mkdir()
    env = dict(launch.ENV, CUDA_CACHE_PATH=str(cache), TORCH_HOME=str(cache / "torch"),
               TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"), HF_HUB_OFFLINE="1")
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    cmd = [launch.PYTHON, "-B", "-u", ROOT / "bench/worker.py",
           *replay.worker_args(field, "M", src, dest)]
    begin = datetime.now(timezone.utc).isoformat()
    mon = launch.measure(cmd, dest, dest / "tmp", dest / "log.txt", env, timeout=LIMIT[args.run])
    launch.write(dest / "monitor.json", mon)
    check_monitor(mon)
    replay.power()
    require(psutil.virtual_memory().available >= 19 * GIB and 0 <= board()[0] <= 12288,
            "host or board limit exceeded")
    stats = launch.get(dest / "stats.json")
    check_stats(stats, field, "M")
    require(all(stats[key] == stats_s[key] for key in ("device", "cuda", "torch", "numpy", "zarr")),
            "runtime differs from S")
    start = time.perf_counter()
    bundle = dest / "bundle"
    count, size = export(replay, bundle, field)
    report = launch.compare(ref, bundle)
    launch.write(dest / "compare.json", report)
    ok = exact(report, field)
    launch.write(dest / "job.json", dict(ok=ok, begin_utc=begin, method="M", reference="S",
                 shape=field.shape, pitch=float(field.pitch), reverse=field.reverse, addressed=address,
                 input_check_s=elapsed, output_processing_s=time.perf_counter() - start,
                 output_bytes=size, stored_chunks=count))
    require(ok, "comparison failed, keep both bundles and inspect compare.json")
    print(args.run, "matched", case + "-S")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--run", choices=LIMIT)
    parser.add_argument("--strip", help="independently verified local strip SHA-256")
    parser.add_argument("--whole", help="independently verified local whole-field SHA-256")
    parser.add_argument("--inputs", type=Path, default=Path("../field-inputs"))
    parser.add_argument("--jobs", type=Path, default=Path("../field-jobs"))
    parser.add_argument("--out", type=Path, default=Path("../stock-jobs"))
    args = parser.parse_args()
    for digest in (args.strip, args.whole):
        if (bool(args.run) != (digest is not None)
                or (digest is not None and not re.fullmatch("[a-f0-9]{64}", digest))):
            parser.error("use --run with both lowercase SHA-256 values or omit all three")
    pin("extension/replay.py", REPLAY)
    sys.path.insert(0, str(ROOT / "extension"))
    import replay
    for name, digest in replay.PINS.items():
        pin(name, digest)
    if args.run:
        sys.path.insert(0, str(ROOT / "bench"))
        run(replay, args)
    else:
        print("After", *replay.JOBS)
        for name, timeout in LIMIT.items():
            case = name.removesuffix("-M")
            field = replay.FIELDS[case]
            print(name, "vs", case + "-S", timeout, "s")
            print(" ", *replay.worker_args(field, "M", field.array, Path(name)))


if __name__ == "__main__":
    main()
