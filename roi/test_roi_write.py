"""Generated CPU tests. From the checkout run python -B roi/test_roi_write.py."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from numcodecs import blosc
from PIL import Image
import zarr

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root), str(root / "profiles"), str(root / "roi")]
from hecate_rows import Rows
from pair_data import Pair
from profiles import profiles
from roi_write import save_regions
from stream_core import Plan


def fake_png(rows, path):
    """Stand in for the provider and check its input contract."""
    pixels = np.stack(list(rows))
    if not isinstance(rows, Rows) or pixels.shape != rows.shape or pixels.dtype != np.uint8:
        raise AssertionError("unexpected PNG row stream")
    with Image.fromarray(pixels) as image:
        image.save(path)


class RegionExport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        blosc.set_nthreads(1)
        cls.enterClassContext(zarr.config.set({"async.concurrency": 1, "threading.max_workers": 1}))

    def setUp(self):
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.dest = self.tmp / "export"
        self.plan = Plan((67, 8, 7), 2.4, True)
        self.box = (2, 1, 5, 3)
        self.flat = np.zeros((2, 3), np.uint8)
        self.deep = np.zeros((67, 2, 3), np.uint8)
        self.pair = self.flat, self.deep

    def save(self, **overrides):
        args = dict(plan=self.plan, boxes=(self.box,), pairs=[self.pair], dest=self.dest,
                    precision="fp32", checkpoint=Path("hecate_2.4um.pth"), write_png=fake_png)
        return save_regions(**{**args, **overrides})

    def test_independent_pairs_reopen_in_both_readers(self):
        boxes = ((11, 9, 269, 268), (265, 266, 278, 271), (277, 270, 278, 271))
        for nz, pitch, reverse, precision, lo, hi in (
                (67, 2.399, True, "bf16", 3, 65), (19, 9.604, False, "fp32", 1, 17)):
            with self.subTest(nz=nz):
                plan = Plan((nz, 271, 278), pitch, reverse, stride=29)
                y, x = np.indices(plan.shape[1:], dtype=np.int32)
                flat = ((7*y + 11*x + 13) % 256).astype(np.uint8)
                deep = np.zeros(plan.shape, np.uint8)
                for z in (lo, lo + 1, hi - 1):
                    deep[z] = (5*y + 3*x + 23*z) % 256
                flat[-1, -1] = 0
                deep[:, -1, -1] = 0
                flat.flags.writeable = deep.flags.writeable = False
                pairs = [(flat[b:d, a:c], deep[:, b:d, a:c]) for a, b, c, d in boxes]
                out = self.tmp / str(nz)
                ckpt = Path("private-directory") / f"hecate_{plan.nominal:.1f}um.pth"
                stats = self.save(plan=plan, boxes=boxes, pairs=pairs, dest=out,
                                  checkpoint=ckpt, precision=precision)

                index = json.loads((out / "index.json").read_bytes())
                names = ["region-0001", "region-0002", "region-0003"]
                self.assertEqual({p.name for p in out.iterdir()}, {"index.json", *names})
                self.assertEqual(index, dict(format="hecate-rows-roi-v1",
                                 parent_shape_zyx=[nz, 271, 278], regions=[
                                     dict(bundle=n, box_xyxy=list(b)) for n, b in zip(names, boxes)]))
                total = 0
                for name, (image, volume), chunks in zip(names, pairs, (12, 3, 0), strict=True):
                    folder = out / name
                    self.assertEqual({p.name for p in folder.iterdir()},
                                     {"image.png", "image.json", "volume.zarr"})
                    spec = json.loads((folder / "image.json").read_bytes())
                    self.assertEqual(spec["checkpoint"], ckpt.name)
                    self.assertEqual(spec["precision"], precision)
                    self.assertEqual(spec["stride"], 29)
                    self.assertEqual(spec["shape_yx"], list(image.shape))
                    with Image.open(folder / "image.png") as png:
                        np.testing.assert_array_equal(np.asarray(png), image, strict=True)
                    tiles = folder / "volume.zarr"
                    stored = list(tiles.glob("[0-9]*"))
                    self.assertEqual(len(stored), chunks)
                    total += sum(p.stat().st_size for p in stored)
                    arr = zarr.open_array(tiles, mode="r", zarr_format=2)
                    np.testing.assert_array_equal(arr[:], volume, strict=True)

                    h, w = image.shape
                    points = [dict(x=0, y=0), dict(x=w-1, y=h-1)]
                    report = profiles(folder, points)
                    self.assertEqual(report["shape_zyx"], list(volume.shape))
                    self.assertEqual(report["z_native"], list(range(lo, hi)))
                    self.assertEqual(report["sampling_um"], pitch)
                    self.assertIs(report["reverse_z"], reverse)
                    desk = Pair(folder)
                    try:
                        self.assertEqual(desk.info()["evaluated_z_interval"], [lo, hi])
                        for result in report["points"]:
                            x, y = result["x"], result["y"]
                            for read in (result, desk.inspect(x, y)):
                                self.assertEqual(read["head2d_u8"], image[y, x])
                                self.assertEqual(read["head3d_u8"], volume[lo:hi, y, x].tolist())
                    finally:
                        desk.close()
                self.assertEqual(stats, dict(regions=3, chunk_files=15, encoded_bytes=total))

    def test_invalid_requests_fail_before_writing(self):
        cases = [dict(boxes=(), pairs=[]), dict(pairs=[]), dict(pairs=[self.pair, self.pair]),
                 dict(precision="other"), dict(checkpoint=Path("private.pth")),
                 dict(dest=self.tmp / "missing" / "export")]
        for box in ((True, 1, 4, 3), (2, 1, 5.0, 3), (2, 1, 2, 3), (-1, 1, 2, 3),
                    (5, 1, 8, 3), (2, 7, 5, 9), (0, 0, 1)):
            cases.append(dict(boxes=(box,)))
        for pair in ((self.flat.T, self.deep), (self.flat, self.deep[1:]),
                     (self.flat.astype(float), self.deep), (self.flat, self.deep.astype(np.int8))):
            cases.append(dict(pairs=[pair]))
        for z in (2, 65):
            bad = self.deep.copy()
            bad[z, 0, 0] = 1
            cases.append(dict(boxes=(self.box, self.box), pairs=[self.pair, (self.flat, bad)]))
        for i, case in enumerate(cases):
            with self.subTest(i=i), self.assertRaises(ValueError):
                self.save(write_png=lambda *_: self.fail("PNG started"), **case)
            self.assertEqual(list(self.tmp.iterdir()), [])

    def test_staged_failures_leave_no_partial_export(self):
        def second_fails(rows, path):
            self.assertFalse(self.dest.exists())
            fake_png(rows, path)
            if path.parent.name == "region-0002":
                raise OSError("simulated disk error")

        with self.assertRaisesRegex(OSError, "disk error"):
            self.save(boxes=(self.box, self.box), pairs=[self.pair] * 2, write_png=second_fails)
        self.assertEqual(list(self.tmp.iterdir()), [])

        def short(rows, path):
            path.write_bytes(next(iter(rows)).tobytes())

        with self.assertRaisesRegex(RuntimeError, "incomplete PNG"):
            self.save(write_png=short)
        self.assertEqual(list(self.tmp.iterdir()), [])

    def test_no_overwrite_at_start_or_during_export(self):
        def competing_writer(rows, path):
            fake_png(rows, path)
            self.dest.mkdir()

        with self.assertRaises(FileExistsError):
            self.save(write_png=competing_writer)
        self.assertEqual(list(self.dest.iterdir()), [])
        with self.assertRaises(ValueError):
            self.save()
        self.assertEqual(list(self.tmp.iterdir()), [self.dest])
        self.assertEqual(list(self.dest.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
