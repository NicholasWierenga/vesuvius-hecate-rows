"""Synthetic only. Stage beside check_result.py and use python -I -B test_checks.py."""
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_result


def sample(method):
    # Independent shape arithmetic. Only scalar dimensions, never an input array.
    z, h, w = 109, 14682, 21231
    p, step, block, d, batch = 256, 128, 128, 64, 2
    e = d - 2
    ceildiv = lambda n, q: (n + q - 1) // q
    ny, nx = (1 + ceildiv(n - p, step) for n in (h, w))
    stripes = ceildiv(h, block)
    keys = stripes * ceildiv(w, block)
    missing = 998
    spill = max(min(i * step, h - p) % p for i in range(ny)) if method == "C" else 0
    png, tile = p * w, e * p * p
    blend = 4 * (e + 2) * (p + spill) * w
    pending = png + tile if method == "C" else (e + 1) * png
    arrays = dict(blend=blend, pending=pending, input=d * (p + 2 * (block - 1)) * w,
                  batch_buffers=batch * p * p * (10 * d + 4), quantize=6 * (e + 2) * p * p)
    reads = dict(input_get_calls=keys, input_get_unique=keys, input_get_misses=missing,
                 input_get_bytes=(keys - missing) * z * block * block)
    stats = dict(mode=method, batch=batch, precision="bf16", total=ny * nx,
                 device="test", cuda="test", torch="test", numpy="test", zarr="test", worker_s=1,
                 active=12617, calls=6800, peak_alloc=5 << 30, peak_reserved=6 << 30,
                 stripes_read=stripes, evaluated_chunks=e * ceildiv(h, p) * ceildiv(w, p),
                 chunk_files=125000, encoded_bytes=125000 * 1024, instrumentation=reads,
                 arrays=arrays, accumulator_bytes=blend, pending_bytes=pending)
    if method == "C":
        stats.update(worker_mode="S", carry_tail_rows=spill, floats=blend, png=png,
                     tile=tile, carry_png_bytes=png, carry_tile_bytes=tile)
    return stats


class Counters(unittest.TestCase):
    def test_valid_and_boundary_groups(self):
        for method in ("S", "C"):
            stats = sample(method)
            check_result.counters(stats, method)
            for active, calls in ((1, 1), (5, 3), (5, 5), (18810, 9405)):
                with self.subTest(method=method, active=active, calls=calls):
                    check_result.counters(dict(stats, active=active, calls=calls), method)

    def test_single_faults(self):
        for method in ("S", "C"):
            stats = sample(method)
            faults = [dict(worker_s=0), dict(device=""), dict(zarr=None),
                      dict(mode="C" if method == "S" else "S"), dict(batch=1),
                      dict(precision="fp32"), dict(active=0, calls=0), dict(active=18811),
                      dict(active=5, calls=2), dict(active=5, calls=6), dict(calls=9406),
                      dict(peak_alloc=0), dict(peak_alloc=7 << 30), dict(peak_reserved=0),
                      dict(peak_reserved=(12 << 30) + 1), dict(chunk_files=0),
                      dict(chunk_files=stats["evaluated_chunks"] + 1), dict(encoded_bytes=0)]
            for key in ("total", "stripes_read", "evaluated_chunks",
                        "accumulator_bytes", "pending_bytes"):
                faults.append({key: stats[key] + 1})
            for group in ("arrays", "instrumentation"):
                for k, v in stats[group].items():
                    faults.append({group: {**stats[group], k: v - 1}})
            if method == "C":
                faults.extend((dict(carry_tail_rows=90), dict(worker_mode="C"), dict(carry_tile_bytes=0)))
            else:
                faults.append(dict(worker_mode="S"))
            for fault in faults:
                with self.subTest(method=method, fault=fault), self.assertRaises(ValueError):
                    check_result.counters({**stats, **fault}, method)


class Support(unittest.TestCase):
    def test_pair_crosses_an_odd_row_boundary(self):
        mask = np.zeros((384, 512), dtype=bool)
        mask[0,-1] = mask[-1,0] = True
        self.assertEqual(check_result.activity(mask), (2, 1))
        mask[0,0] = True
        self.assertEqual(check_result.activity(mask), (3, 2))

    def test_exact_depth_and_sparse_inventory(self):
        with tempfile.TemporaryDirectory() as base:
            root = Path(base)
            row = root / "0" / "0"
            row.mkdir(parents=True)
            a = np.zeros((109,128,128), dtype=np.uint8)
            for x,z in enumerate((21,22,23,84,85,86)):
                a[z,2,x] = 1
            (row/"1").write_bytes(a.tobytes())
            mask = check_result.source_mask(root, (109,129,257), lambda: None, stored=1)
            self.assertEqual(np.flatnonzero(mask[2]).tolist(), [129,130,131,132])
            self.assertEqual(mask.sum(), 4)
            with self.assertRaises(ValueError):
                check_result.source_mask(root, (109,129,257), lambda: None, stored=2)
            (row/"1").write_bytes(b"short")
            with self.assertRaises(ValueError):
                check_result.source_mask(root, (109,129,257), lambda: None, stored=1)


class Tiles(unittest.TestCase):
    # The final XY tile has only three valid rows and one valid column.
    shape, span = (5, 259, 257), (1, 4)

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name) / "volume.zarr"
        self.folder.mkdir()
        for name in (".zarray", ".zattrs"):
            (self.folder / name).write_bytes(b"{}")
        self.put("1.0.0", (255, 255))
        self.put("3.1.1", (2, 0))

    def put(self, name, *points):
        tile = np.zeros((256, 256), dtype=np.uint8)
        for point in points:
            tile[point] = 1
        (self.folder / name).write_bytes(tile.tobytes())

    @staticmethod
    def read_tile(path):
        raw = path.read_bytes()
        return (np.frombuffer(raw, dtype=np.uint8).reshape(256, 256),
                hashlib.sha256(raw).digest(), len(raw))

    def check(self):
        return check_result.tiles(self.folder, self.shape, self.span, self.read_tile, lambda: None)

    def test_sparse_and_endpoints(self):
        self.assertEqual(self.check(), (2, 2 * 256 * 256))

    def test_fail_closed(self):
        for name, points in (("0.0.0", [(0, 0)]), ("4.0.0", [(0, 0)]),
                             ("2.0.0", []), ("2.1.0", [(2, 0), (3, 0)]),
                             ("2.0.1", [(0, 0), (0, 1)]), (".zgroup", [(0, 0)])):
            with self.subTest(name=name):
                self.put(name, *points)
                try:
                    with self.assertRaises(ValueError):
                        self.check()
                finally:
                    (self.folder / name).unlink()


if __name__ == "__main__":
    unittest.main()
