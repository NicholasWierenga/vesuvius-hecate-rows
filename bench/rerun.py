"""Launch one AC-powered comparison arm on a fresh Windows checkout."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import sys

import psutil

BASE = Path(__file__).resolve().parents[1]


def layout(kind, mode, suffix):
    order = {
        "fine": {10: "SDP", 11: "DPS", 12: "PSD"},
        "coarse": {10: "PSD", 11: "SDP", 12: "DPS"},
    }
    reverse = int(kind == "coarse")
    if mode == "M":
        if suffix != 20:
            raise ValueError("the optional two-pass check uses suffix 20")
        reference = "P"
    else:
        if suffix not in order[kind]:
            raise ValueError("expected 10, 11 or 12")
        first = order[kind][10][0]
        reference = (None if mode == first else first) if suffix == 10 else "P"
    prefix = BASE / "runs" / f"main-{kind}-{reverse}"
    root = Path(f"{prefix}-{mode}{suffix}")
    ref = None if reference is None else Path(f"{prefix}-{reference}10")
    return root, ref


def ready(root, ref):
    if os.path.lexists(root):
        raise FileExistsError("choose a fresh job")
    if ref is None:
        return
    stats = ref / "stats.json"
    monitor = ref / "monitor.json"
    if not (stats.is_file() and monitor.is_file() and
            json.loads(monitor.read_bytes())["exit"] == 0 and
            all((ref / "bundle" / f).is_file() for f in (
                "image.png", "image.json", "volume.zarr/.zarray", "volume.zarr/.zattrs"))):
        raise ValueError(f"missing completed reference {ref.name}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["fine", "coarse"])
    p.add_argument("mode", choices=list("PSDM"))
    p.add_argument("suffix", type=int)
    p.add_argument("--plan", action="store_true", help="print paths only, no execution")
    a = p.parse_args()
    try:
        root, ref = layout(a.kind, a.mode, a.suffix)
        print(json.dumps({"name":root.name,"reference":ref.name if ref else None}))
        if a.plan:
            return
        if os.name != "nt":
            p.error("the monitored comparison requires Windows")
        if not os.environ.get("HECATE_ROWS_PYTHON") or not Path(os.environ["HECATE_ROWS_PYTHON"]).is_file():
            p.error("set HECATE_ROWS_PYTHON to the Python executable with CUDA Torch")
        ready(root, ref)
        for directory in ("trial","temp","runs"):
            if not (BASE / directory).is_dir():
                p.error("create the benchmark directories first")
        status = (ctypes.c_ubyte * 12)()
        if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)) or status[0] != 1:
            p.error("external power required")
        current = psutil.Process()
        available = current.cpu_affinity()
        ids = os.environ.get("HECATE_ROWS_CORES")
        cores = [int(s) for s in ids.split(",")] if ids else available[:3]
        if not 1 <= len(cores) <= 3 or len(set(cores)) != len(cores) or not set(cores) <= set(available):
            p.error("use one to three permitted logical CPUs")
        current.cpu_affinity(cores)
    except (ValueError, KeyError, OSError) as e:
        p.error(str(e))
    import launch
    launch.execute("main", a.kind, a.kind == "coarse", a.mode, a.suffix, ref)


if __name__ == "__main__":
    main()
