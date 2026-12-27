"""Plan one supplemental C comparison. Only --run starts a Windows worker."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
WORKER = ROOT / "carry_case/c_worker.py"
# Extra float rows and worker timeout in seconds, independent of the earlier S deadlines.
CONTROLS = {"strip": (128, 360), "whole": (32, 635)}
PINS = {
    "extension/replay.py": "1f73a2e6c0340faf8080217adc35e3ac4827e3c3940154caa3b98c3799ab5d1e",
    "design/carry.py": "7ca24696548ce83485da9bf212f12f4fdd917e44c1e16383e6b524ebac5cbf58",
    "carry_case/c_worker.py": "572a2323f8b2c8ba6a96eec96876d854ffb79db5200621085eeed9d327053db9",
}


def check_sources(pins):
    for name, pin in pins.items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != pin:
            raise ValueError("unexpected code " + name)


def matched(report):
    return (report["ok"] is True and report["nonempty_arrays"] == [2, 2]
            and report["file_digest_mismatches"] == 0)


def previous(replay, jobs, identities):
    """Check trusted local receipts from all six earlier jobs."""
    for name, (case, mode) in replay.JOBS.items():
        folder = jobs / name
        field = replay.FIELDS[case]
        first = field.order[0]
        job = json.loads((folder / "job.json").read_bytes())
        monitor = json.loads((folder / "monitor.json").read_bytes())
        replay.require(job["ok"] is True and job["method"] == mode
                       and job["addressed"] == identities[case] and job["shape"] == list(field.shape)
                       and job["pitch"] == float(field.pitch) and job["reverse"] is field.reverse
                       and job["reference"] == (None if mode == first else first)
                       and monitor["exit"] == 0 and not monitor.get("stopped"), "failed " + name)
        if mode != first:
            replay.require(matched(json.loads((folder / "compare.json").read_bytes())), "mismatch " + name)


def same_work(left, right):
    """Check S and C activity counters. Counts alone cannot establish order."""
    totals = ("total", "active", "calls", "stripes_read", "evaluated_chunks", "chunk_files", "encoded_bytes")
    reads = ("input_get_calls", "input_get_unique", "input_get_misses", "input_get_bytes")
    return (all(left[k] == right[k] for k in totals)
            and all(left["instrumentation"][k] == right["instrumentation"][k] for k in reads))


def run(replay, field, args):
    require = replay.require
    case = args.field
    tail, timeout = CONTROLS[case]
    identities = {"whole": args.whole, "strip": args.strip}
    require(os.name == "nt" and (ROOT / "temp/cache").is_dir(), "prepare the Windows benchmark")
    import psutil
    proc = psutil.Process()
    available = proc.cpu_affinity()
    ids = os.environ.get("HECATE_ROWS_CORES")
    cores = list(map(int, ids.split(","))) if ids else available[:3]
    require(1 <= len(cores) <= 3 and len(set(cores)) == len(cores) and set(cores) <= set(available),
            "choose the same permitted cores as S")
    proc.cpu_affinity(cores)
    replay.power()
    inputs, jobs, out = (p.resolve() for p in (args.inputs, args.jobs, args.out))
    dest = out / f"{case}-C"
    require(out.is_dir() and not os.path.lexists(dest)
            and not any(out.is_relative_to(root) for root in (inputs, jobs, ROOT)), "use a fresh output")
    previous(replay, jobs, identities)
    import launch
    from compare import profile
    require(launch.PYTHON.is_file(), "set HECATE_ROWS_PYTHON")
    ref = jobs / f"{case}-S" / "bundle"
    baseline = launch.get(ref.parent / "stats.json")
    require(baseline["mode"] == "S" and baseline["precision"] == "bf16" and baseline["batch"] == field.batch
            and baseline["chunk_files"] == replay.check_export(profile(ref), field), "wrong S reference")
    require(shutil.disk_usage(out).free >= 12 * 2**30, "need 12 GiB free disk")
    src = inputs / field.array
    start = time.perf_counter()
    identity = replay.verify(src, field)
    elapsed = time.perf_counter() - start
    require(identity == identities[case], f"{case} identity changed")
    replay.power()
    dest.mkdir()
    cmd = [launch.PYTHON, "-B", "-u", WORKER, *replay.worker_args(field, "C", src, dest)]
    begin = datetime.now(timezone.utc).isoformat()
    monitor = launch.measure(cmd, dest, dest / "tmp", dest / "log.txt", launch.ENV, timeout=timeout)
    launch.write(dest / "monitor.json", monitor)
    require(monitor["exit"] == 0 and not monitor.get("stopped")
            and monitor["peak_tree_bytes"] <= 23 * 2**29, "worker stopped or exceeded RAM limit")
    stats = launch.get(dest / "stats.json")
    require(stats["mode"] == "C" and stats["worker_mode"] == "S" and stats["carry_tail_rows"] == tail
            and stats["batch"] == field.batch and stats["precision"] == "bf16"
            and stats["peak_reserved"] <= 12 * 2**30, "worker checks failed")
    require(same_work(baseline, stats), f"{case}-S and {case}-C activity counts differ")
    replay.power()
    start = time.perf_counter()
    bundle = dest / "bundle"
    count = replay.check_export(profile(bundle), field)
    require(count == stats["chunk_files"], "wrong C chunk count")
    size = sum(p.stat().st_size for p in bundle.rglob("*") if p.is_file())
    report = launch.compare(ref, bundle)
    launch.write(dest / "compare.json", report)
    require(matched(report), f"{case}-S and {case}-C differ or contain an empty output")
    launch.write(dest / "job.json", dict(ok=True, begin_utc=begin, shape=field.shape, method="C",
                 pitch=float(field.pitch), reverse=field.reverse, addressed=identity, input_check_s=elapsed,
                 output_processing_s=time.perf_counter() - start, output_bytes=size, stored_chunks=count,
                 reference="S"))
    print(f"{case}-C matched {case}-S")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--field", choices=CONTROLS, default="strip", help="one C control (default: strip)")
    parser.add_argument("--run", action="store_true")
    parser.add_argument("--whole", help="locally verified whole-field SHA-256")
    parser.add_argument("--strip", help="locally verified strip SHA-256")
    parser.add_argument("--inputs", type=Path, default=Path("../field-inputs"))
    parser.add_argument("--jobs", type=Path, default=Path("../field-jobs"))
    parser.add_argument("--out", type=Path, default=Path("../carry-jobs"))
    args = parser.parse_args(argv)
    for digest in (args.whole, args.strip):
        if args.run != (digest is not None) or (digest is not None and
                (len(digest) != 64 or set(digest) - set("0123456789abcdef"))):
            parser.error("use --run with both lowercase SHA-256 values, or omit all three")
    check_sources(PINS)
    sys.path[:0] = [str(ROOT / "extension"), str(ROOT / "bench")]
    import replay
    check_sources(replay.PINS)
    field = replay.FIELDS[args.field]
    if args.run:
        run(replay, field, args)
    else:
        print("After", *replay.JOBS, f"compare {args.field}-C to {args.field}-S")
        print("Worker arguments:", *replay.worker_args(field, "C", field.array, Path(f"{args.field}-C")))


if __name__ == "__main__":
    main()
