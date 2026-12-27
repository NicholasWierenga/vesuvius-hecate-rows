"""Generate three synthetic ROI pairs and check every byte against a full row run."""
import argparse
import json
import os
import sys
import tempfile
from contextlib import closing
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import zarr
from numcodecs import blosc
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "profiles"), str(HERE.parent)]
from pair_data import Pair
from profiles import profiles
from roi_core import predict
from roi_write import save_regions
from stream_core import Plan, run_rows

PLAN = Plan((21, 481, 871), 9.6, reverse=True, batch=4)
BOXES = ((272, 80, 592, 400), (400, 112, 784, 368), (826, 438, 871, 481))
NOTICE = ("SYNTHETIC DEMO. Generated rosettes and simulated scores. No scan or model.\n"
          "The checkpoint name selects the viewer layout only. No weights were loaded.")


def rosettes():
    """Three rosettes turn through 16 planes. Each hub carries a linear ramp."""
    field = np.zeros(PLAN.shape, np.uint8)
    y, x = np.ogrid[:field.shape[1], :field.shape[2]]
    u, v = (x - 432 + 160) % 320 - 160, y - 240
    radius = np.hypot(u, v).astype("f4")
    angle = np.arctan2(v, u).astype("f4")
    hub = np.exp(-(radius / 6)**2)
    for t in range(16):
        wave = np.cos(6 * (angle - (t - 7) * np.pi / 160))
        gap = np.minimum(abs(radius - (42 + 15 * wave)), abs(radius - (84 - 32 * wave)))
        gap = np.minimum(gap, abs(radius - (126 + 13 * wave)))
        trace = 52 * np.exp(-(gap / 7)**2) + 176 * np.exp(-(gap / 2.4)**2)
        brightness = .28 + .72 * np.cos((t - 7) * np.pi / 9)**6
        field[t + 3] = np.rint(np.maximum((48 + 12 * t) * hub, brightness * trace))
    field.flags.writeable = False
    return field


def callback():
    """Return a positive blend window and two stateless, weighted toy heads."""
    axis = np.arange(PLAN.side, dtype="f4")
    tap = (1 + np.minimum(axis, axis[::-1])) / 32
    window = np.outer(tap, tap)
    level = np.arange(PLAN.depth, dtype="f4")[:, None, None]

    def evaluate(origins, raw):
        # Make changing the original patch grid, active batch or slot matter.
        batch = sum((i + 1) * (2*y + x) for i, (y, x) in enumerate(origins))
        shifts = [((batch + x - y + 13*i) % 17 - 8) / 8 for i, (y, x) in enumerate(origins)]
        peak = raw.max(axis=1).astype("f4")
        bias = np.asarray(shifts, dtype="f4")[:, None, None] * (1 - peak / 228)
        weight = window * (peak > 0)
        flat = (peak - 132) / 48 + bias
        deep = (raw.astype("f4") - 120) / 24 + (level - 9) / 6 + bias[:, None]
        return weight / (1 + np.exp2(-flat)), weight[:, None] / (1 + np.exp2(-deep))

    return window, evaluate


def full_reference(field):
    """Collect the entire independent row stream in RAM for this small example."""
    volume = np.zeros_like(field)

    def put(z, y, x, slab):
        d, h, w = slab.shape
        volume[z:z+d, y:y+h, x:x+w] = slab

    rows = run_rows(PLAN, field, *callback(), put)
    return np.stack(list(rows)), volume


def write_png(rows, path):
    with Image.fromarray(np.stack(list(rows))) as image:
        image.save(path)


def mark(path):
    record = {"synthetic_demo": True, "checkpoint_loaded": False, "generator": "roi/example.py",
              **json.loads(path.read_bytes())}
    path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def check(folder, box, reference):
    x0, y0, x1, y1 = box
    image, volume = reference
    with Image.open(folder / "image.png") as png:
        np.testing.assert_array_equal(np.asarray(png), image[y0:y1, x0:x1], strict=True)
    saved = zarr.open_array(folder / "volume.zarr", mode="r", zarr_format=2)
    np.testing.assert_array_equal(saved[:], volume[:, y0:y1, x0:x1], strict=True)

    # Follow one parent point in both overlapping windows, then check the empty one.
    has_hub = x0 <= 432 < x1 and y0 <= 240 < y1
    x, y = (432 - x0, 240 - y0) if has_hub else (0, 0)
    query = profiles(folder, [{"x": x, "y": y}])
    point = query["points"][0]
    with closing(Pair(folder)) as desk:
        if not desk.generated or query["z_native"] != list(range(3, 19)):
            raise ValueError("unexpected demo label or depth interval")
        for result in (point, desk.inspect(x, y)):
            np.testing.assert_equal(result["head2d_u8"], int(image[y0+y, x0+x]))
            np.testing.assert_equal(result["head3d_u8"], volume[3:19, y0+y, x0+x].tolist())
    profile = point["head3d_u8"]
    pixel = point["head2d_u8"]
    np.testing.assert_equal((pixel, profile[0], profile[-1]),
                            (204, 51, 227) if has_hub else (0, 0, 0))
    return (f"{folder.name}   X {x:3}  Y {y:3}   map {pixel:3}   "
            f"Z[3] {profile[0]:3}   Z[18] {profile[-1]:3}")


def run(out):
    if os.path.lexists(out) or not out.parent.is_dir():
        raise ValueError("choose a new directory under an existing local parent")
    print(NOTICE)
    field = rosettes()
    reference = full_reference(field)
    pairs, stats = predict(PLAN, field, BOXES, *callback(), cache_bytes=2**20, array_mib=32)
    lines = []
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".synthetic-") as stage:
        root = Path(stage) / "demo"
        # The paired schema requires this basename. Mark all records before release.
        save_regions(PLAN, BOXES, pairs, root, precision="fp32", write_png=write_png,
                     checkpoint=Path("hecate_9.6um.pth"))
        index = mark(root / "index.json")
        for item, box in zip(index["regions"], BOXES, strict=True):
            np.testing.assert_equal(item["box_xyxy"], list(box))
            folder = root / item["bundle"]
            mark(folder / "image.json")
            mark(folder / "volume.zarr" / ".zattrs")
            lines.append(check(folder, box, reference))
        report = NOTICE + "\n\n" + "\n".join(lines) + "\n"
        (root / "README.txt").write_text(report, encoding="utf-8")
        if os.path.lexists(out):
            raise FileExistsError("destination created during example")
        root.rename(out)
    print(*lines, sep="\n")
    print(f"PASS  All PNG and full-depth Zarr bytes match the parent row run. "
          f"ROI visited {stats['touched_patches']} of {stats['parent_patches']} patches.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, allow_abbrev=False,
        epilog="CPU only. No model, data or download needed. The ROI plan allows 32 MiB "
               "for major arrays including a 1 MiB tile cache. The generated input, full "
               "reference, Python and codecs need additional memory.")
    parser.add_argument("new_directory", metavar="NEW_DIRECTORY", type=Path,
                        help="unused local directory name under an existing parent")
    args = parser.parse_args()
    blosc.set_nthreads(1)
    with zarr.config.set({"async.concurrency": 1, "threading.max_workers": 1}):
        try:
            run(args.new_directory)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
