"""Fresh-process supplemental C arm. Same positional arguments as bench/worker.py, mode C."""
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "design")]
import carry
from stream_core import Plan as StreamPlan, block_height


class Plan(StreamPlan):
    """Use the original pre-load array guard with the carry allocation sizes."""

    def payload(self, chunk_y):
        arrays = super().payload(chunk_y)
        sizes = carry.sizes(self)
        _, h, w = self.shape
        arrays.update(
            blend=sizes["floats"],
            pending=sizes["png"] + sizes["tile"],
            quantize=6 * (self.depth - 2 * self.margin + 2) * min(h, carry.T) * min(w, carry.T),
        )
        return arrays


def run_rows(job, volume, window, evaluate, write3, stats=None, *, dense=False):
    """Only count forwarded calls. No additional patch, stripe or output copies."""
    if dense or tuple(volume.shape) != tuple(job.shape) or np.dtype(volume.dtype) != np.uint8:
        raise ValueError("Expected a matching uint8 volume for the carry arm")
    p = job.side
    if (window.shape != (p, p) or window.dtype != np.float32
            or not np.isfinite(window).all() or not (window > 0).all()):
        raise ValueError("Invalid float32 blend weights")
    if stats is None:
        stats = {}
    arrays = job.payload(block_height(volume, job))
    if stats.setdefault("arrays", arrays) != arrays:
        raise ValueError("Preflight array plan changed")
    active = calls = stripes = chunks = 0

    class Source:
        chunks = getattr(volume, "chunks", None)

        def __getitem__(self, key):
            nonlocal stripes
            result = volume[key]
            stripes += 1
            return result

    def counted(origins, raw):
        nonlocal active, calls
        flat, deep = evaluate(origins, raw)
        n = len(origins)
        if (flat.shape != (n, p, p) or deep.shape != (n, job.depth, p, p)
                or flat.dtype != np.float32 or deep.dtype != np.float32):
            raise ValueError("Invalid weighted outputs")
        active += n
        calls += 1
        return flat, deep

    def emit(z, y, x, planes):
        nonlocal chunks
        write3(z, y, x, planes)
        chunks += len(planes)

    yield from carry.carry_rows(job, Source(), window, counted, emit, stats)
    sizes = carry.sizes(job)
    if any(stats[key] != sizes[key] for key in ("floats", "png", "tile")):
        raise ValueError("Actual carry allocations differ from plan")
    totals = [sum(1 for _ in job.starts(n)) for n in job.shape[1:]]
    stats.update(
        total=totals[0] * totals[1], active=active, calls=calls,
        stripes_read=stripes, evaluated_chunks=chunks,
        accumulator_bytes=stats["floats"], pending_bytes=stats["png"] + stats["tile"],
        carry_png_bytes=stats["png"], carry_tile_bytes=stats["tile"],
        carry_tail_rows=sizes["tail"],
    )


def main():
    if len(sys.argv) != 9 or sys.argv[1] != "C":
        raise SystemExit("c_worker.py C INPUT BUNDLE SPACING REVERSE BATCH PRECISION STATS_JSON")
    records = Path(sys.argv[-1])
    if os.path.lexists(records):
        raise FileExistsError("Use a new stats file")
    sys.path.insert(0, str(ROOT / "bench"))
    import worker

    # The ordinary S path still owns loading, instrumentation, both heads and output.
    worker.adapter.Plan = Plan
    worker.adapter.run_rows = run_rows
    with tempfile.TemporaryDirectory(dir=records.parent, prefix=".c-stats-") as tmp:
        scratch = Path(tmp) / "worker.json"
        sys.argv[1], sys.argv[-1] = "S", str(scratch)
        worker.main()
        result = json.loads(scratch.read_bytes())
        if result["mode"] != "S" or "carry_tail_rows" not in result:
            raise ValueError("Missing carry instrumentation")
        result.update(worker_mode="S", mode="C")
        with records.open("x", encoding="utf8") as f:
            json.dump(result, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
