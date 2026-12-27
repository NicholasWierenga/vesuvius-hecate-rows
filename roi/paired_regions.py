"""Compute both Hecate heads for rectangles on one fixed local parent grid."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

# Run from a trusted checkout containing roi/ and hecate_rows.py.
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import hecate_rows as rows
from stream_core import Plan
from grid import counts, groups, validate_boxes
from roi_core import guard, predict
from tiles import TileReader
from roi_write import save_regions


def arguments():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = p.add_subparsers(required=True, dest="action")
    for name in ("plan", "run"):
        a = modes.add_parser(name, allow_abbrev=False)
        if name == "plan":
            a.add_argument("--shape", nargs=3, type=int, required=True, metavar=("Z", "Y", "X"))
        else:
            for key in ("input", "out", "provider", "checkpoint"):
                a.add_argument("--" + key, required=True, type=Path)
            a.add_argument("--expect-plan", type=Path,
                           help="check a saved private plan and stage launch.json with the result")
        a.add_argument("--source-note", type=Path,
                       help="private input identity and XY translation, verified by the caller")
        a.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        a.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
        a.add_argument("--array", default="0")
        a.add_argument("--spacing-um", required=True, type=float)
        a.add_argument("--reverse", action="store_true")
        a.add_argument("--stride", type=int)
        a.add_argument("--batch-size", type=int, default=1)
        a.add_argument("--array-mib", type=int, default=2048)
        a.add_argument("--cache-mib", type=int, default=64)
        source = a.add_mutually_exclusive_group(required=True)
        source.add_argument("--box", type=int, nargs=4, action="append",
                            metavar=("X0", "Y0", "X1", "Y1"), help="repeatable, half-open")
        source.add_argument("--boxes", type=Path, help="trusted JSON list of [x0,y0,x1,y1]")
    return p


def requests_for(args):
    raw = args.box
    if args.boxes is not None:
        raw = json.loads(args.boxes.read_bytes())
    if not isinstance(raw, list) or not raw or any(type(x) is not list for x in raw):
        raise ValueError("expected a nonempty JSON list of rectangles")
    return tuple(tuple(b) for b in raw)


def checked_plan(args, shape, boxes):
    plan = Plan(tuple(shape), args.spacing_um, args.reverse, args.stride, args.batch_size)
    validate_boxes(plan, boxes)
    if (plan.shape[0] >= 2**31 or any(max(r-x, b-y) > 131072 or (r-x)*(b-y) > 384*1024**2
                                      for x, y, r, b in boxes)):
        raise ValueError("requested shape exceeds viewer limits")
    sizes = guard(plan, boxes, args.cache_mib * 2**20, args.array_mib)
    return plan, sizes


def _digest(value):
    encoded = json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False)
    return hashlib.sha256(encoded.encode("ascii")).hexdigest()


def _launch(args, plan, boxes):
    """Describe a private launch. A source claim must be verified separately."""
    claim = None
    if args.source_note:
        claim = json.loads(args.source_note.read_bytes())
        if not isinstance(claim, dict) or set(claim) != {"inventory_sha256", "origin_xy"}:
            raise ValueError("source note needs inventory_sha256 and origin_xy")
        sha, xy = claim["inventory_sha256"], claim["origin_xy"]
        if (not isinstance(sha, str) or len(sha) != 64 or set(sha) - set("0123456789abcdef")
                or xy is not None and (type(xy) is not list or len(xy) != 2
                                      or any(type(n) is not int or n < 0 for n in xy))):
            raise ValueError("invalid inventory digest or zero-based XY translation")
    names = ("hecate_rows.py", "stream_core.py", "roi/grid.py", "roi/tiles.py",
             "roi/paired_regions.py", "roi/roi_core.py", "roi/roi_write.py")
    code = {n: hashlib.sha256((HERE.parent / n).read_bytes()).hexdigest() for n in names}
    checkpoint = f"hecate_{plan.nominal:.1f}um.pth"
    pins = {k: rows.PIN[k] for k in ("hecate.py", "hecate_shared_output.py", checkpoint)}
    return dict(format="hecate-rows-launch-v1", shape_zyx=plan.shape, spacing_um=plan.spacing,
                reverse_z=plan.reverse, stride=plan.step, batch_size=plan.batch,
                device=args.device, precision=args.precision, requested_array=args.array,
                cache_mib=args.cache_mib, array_mib=args.array_mib, boxes_sha256=_digest(boxes),
                code_sha256=code, pins_sha256=pins, supplied_source_claim=claim)


def schedule(args):
    if args.device == "cpu" and args.precision != "fp32":
        raise ValueError("CPU runs require fp32")
    boxes = requests_for(args)
    plan, sizes = checked_plan(args, args.shape, boxes)
    launch = _launch(args, plan, boxes)
    parent_patches, parent_groups = counts(plan)
    batches = positions = direct = 0
    for _, group, recipients in groups(plan, boxes):
        batches += 1
        positions += len(group)
        direct += sum(bool(ids) for ids in recipients)
    return dict(regions=len(boxes), shape_zyx=plan.shape, scored_z=plan.span,
                parent_patches=parent_patches, parent_groups=parent_groups,
                touched_groups=batches, touched_patches=positions,
                direct_patches=direct, companion_patches=positions-direct,
                planned_arrays=sizes, launch_sha256=_digest(launch))


def run(args):
    if os.path.lexists(args.out) or not args.out.parent.is_dir():
        raise ValueError("use a new output directory under an existing parent")
    if not args.input.exists() or args.out.resolve().is_relative_to(args.input.resolve()):
        raise ValueError("supply an immutable local input separate from the destination")
    if args.device == "cpu" and args.precision != "fp32":
        raise ValueError("CPU runs require fp32")
    boxes = requests_for(args)
    runtime = rows.provider(args.provider / "hecate.py")
    helper = rows.provider(args.provider / "hecate_shared_output.py")
    volume = runtime.open_volume(args.input, args.array)
    plan, _ = checked_plan(args, volume.shape, boxes)
    launch = None
    if args.expect_plan:
        saved = json.loads(args.expect_plan.read_bytes())
        launch = _launch(args, plan, boxes)
        if not isinstance(saved, dict) or saved.get("launch_sha256") != _digest(launch):
            raise ValueError("launch settings differ from the saved plan")
    elif args.source_note:
        raise ValueError("a run with --source-note requires --expect-plan")
    # Reject an unsupported layout or inadequate tile cache before loading weights.
    cache = args.cache_mib * 2**20
    TileReader(plan, volume, cache_bytes=cache)
    if args.checkpoint.name != f"hecate_{plan.nominal:.1f}um.pth":
        raise ValueError("checkpoint basename must match the declared spacing")
    rows.check_pin(args.checkpoint, rows.PIN[args.checkpoint.name])
    model = runtime.load_model(args.checkpoint, args.device)
    window, evaluate = rows.kernel(plan, model, helper, args)
    pairs, stats = predict(plan, volume, boxes, window, evaluate,
                           cache_bytes=cache, array_mib=args.array_mib)
    stats["export"] = save_regions(plan, boxes, pairs, args.out, precision=args.precision,
                                   checkpoint=args.checkpoint, write_png=runtime.write_png,
                                   launch=launch)
    return stats


if __name__ == "__main__":
    parser = arguments()
    args = parser.parse_args()
    try:
        report = schedule(args) if args.action == "plan" else run(args)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))
