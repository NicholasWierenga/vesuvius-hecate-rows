"""Generate both seven-box requests. Optionally check and save their regional plans."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import NamedTuple


class Field(NamedTuple):
    shape: tuple[int, int, int]
    side: int
    spacing: str
    batch: int
    reverse: bool
    expected: dict


FIELDS = {
    "whole": Field((21, 3671, 5308), 64, "9.604", 8, True, dict(
        scored_z=[3, 19], parent_groups=2352, parent_patches=18810,
        touched_groups=40, touched_patches=314, direct_patches=141, companion_patches=173)),
    "strip": Field((109, 1024, 15827), 256, "2.399", 2, False, dict(
        scored_z=[23, 85], parent_groups=431, parent_patches=861,
        touched_groups=22, touched_patches=43, direct_patches=33, companion_patches=10)),
}


def rectangles(field):
    """A through G in local, half-open XY coordinates."""
    _, h, w = field.shape
    # Round half the dimension to the nearest multiple of 256, ties upward.
    u, v = (256 * ((n + 256) // 512) for n in (w, h))
    origins = [(u - 80 + 72*i, v - 64 + 16*i, 160, 128) for i in range(3)]
    origins.extend([
        (0, 0, 117, 75),
        (w - 141, h - 91, 141, 91),
        (w // 4 + 7, 3*h // 4 - 95, 59, 191),
        (w - field.side - 24, v - 50, 64, 97),
    ])
    return [[x, y, x + width, y + height] for x, y, width, height in origins]


def plan(field, boxes):
    program = Path(__file__).resolve().with_name("paired_regions.py")
    command = [sys.executable, "-I", "-B", str(program), "plan",
               "--shape", *map(str, field.shape), "--spacing-um", field.spacing,
               "--stride", str(field.side // 2), "--batch-size", str(field.batch),
               "--cache-mib", "128", "--array-mib", "2048", "--array", "0",
               "--device", "cuda", "--precision", "bf16", "--boxes", str(boxes)]
    if field.reverse:
        command.append("--reverse")
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    result = subprocess.run(command, stdout=subprocess.PIPE, check=True, env=env)
    report = json.loads(result.stdout)
    if not isinstance(report, dict):
        raise ValueError(f"{boxes.name} expected a JSON plan object")
    expected = dict(regions=7, shape_zyx=list(field.shape), **field.expected)
    for key, value in expected.items():
        if report.get(key) != value:
            raise ValueError(f"{boxes.name} expected {key} = {value}, got {report.get(key)}")
    digest = report.get("launch_sha256")
    if not isinstance(digest, str) or len(digest) != 64 or set(digest) - set("0123456789abcdef"):
        raise ValueError(f"{boxes.name} requires a plan with a launch digest")
    return report


def generate(out, with_plans):
    if os.path.lexists(out) or not out.parent.is_dir():
        raise ValueError("choose a new directory under an existing private parent")
    messages = []
    with tempfile.TemporaryDirectory(dir=out.parent) as stage:
        folder = Path(stage) / "requests"
        folder.mkdir(mode=0o700)
        for name, field in FIELDS.items():
            boxes = folder / f"boxes-{name}.json"
            boxes.write_text(json.dumps(rectangles(field)), encoding="utf-8")
            message = f"{boxes.name}   7 boxes"
            if with_plans:
                report = plan(field, boxes)
                saved = folder / f"plan-{name}.json"
                saved.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                message += (f"   {saved.name}   {report['touched_groups']} batches"
                            f"   {report['touched_patches']} of {report['parent_patches']} slots")
            messages.append(message)
        if os.path.lexists(out):
            raise FileExistsError("destination created during planning")
        folder.rename(out)
    print(*messages, sep="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("directory", type=Path, help="unused directory under a private local parent")
    parser.add_argument("--plan", action="store_true",
                        help="also call paired_regions.py plan (needs NumPy, no data or GPU)")
    args = parser.parse_args()
    try:
        generate(args.directory, args.plan)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
