"""Generated data only. Put the stock Hecate Rows checkout on PYTHONPATH."""
from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from stream_core import Plan, Reader
from tiles import TileReader


class Blocks:
    """Expose the same positive-step basic indexing used with a Zarr array."""

    def __init__(self, data, chunks):
        self.data, self.chunks = data, chunks
        self.shape, self.dtype = data.shape, data.dtype
        self.calls = []

    def __getitem__(self, index):
        self.calls.append(index)
        return self.data[index]


class TileTests(unittest.TestCase):
    def compare(self, plan, array, source, origins, budget):
        d, p = plan.depth, plan.side
        # Reverse the whole Z axis before a floor-centred crop.
        start = (array.shape[0] - d) // 2
        selected = (array[::-1] if plan.reverse else array)[start:start+d]
        reader = TileReader(plan, source, cache_bytes=budget)
        out = np.empty((d, p, p), dtype=np.uint8)
        for y, x in origins:
            with self.subTest(shape=array.shape, reverse=plan.reverse, y=y, x=x):
                patch = selected[:, y:y+p, x:x+p]
                expected = np.zeros_like(out)
                expected[:, :patch.shape[1], :patch.shape[2]] = patch
                active = bool(expected.any())
                # Stock Reader discards earlier rows. Reset for arbitrary order,
                # and supply the zero padding normally initialized by run_rows.
                stock = np.zeros_like(out)
                self.assertIs(Reader(plan, source).copy(y, x, stock), active)
                out.fill(247)
                self.assertIs(reader.copy(y, x, out), active)
                self.assertTrue(np.array_equal(out, expected))
                self.assertTrue(np.array_equal(out, stock))
        stats = reader.stats()
        self.assertEqual(stats["copies"], len(origins))
        self.assertLessEqual(stats["cache_peak_bytes"], budget)
        self.assertEqual(stats, json.loads(json.dumps(stats, allow_nan=False)))
        return stats

    def test_arbitrary_order_both_depths_and_uneven_edges(self):
        rng = np.random.default_rng(68)
        for spacing, shape, chunks in (
            (9.6, (21, 101, 157), (7, 23, 33)),
            (9.6, (16, 1, 1), (16, 128, 256)),
            (9.6, (22, 35, 135), (1, 5, 39)),
            (2.4, (67, 271, 269), (19, 97, 124)),
            (2.4, (70, 11, 42), (71, 17, 17)),
        ):
            source = rng.integers(0, 256, size=shape, dtype=np.uint8)
            _, h, w = shape
            anchors = [(h-1, w-1), (0, 0), (h//2, w//2), (0, w-1), (h-1, 0)]
            anchors.extend((rng.integers(h), rng.integers(w)) for _ in range(4))
            for reverse in (False, True):
                plan = Plan(shape, spacing, reverse)
                budget = plan.depth * min(h, chunks[1]) * min(w, chunks[2])
                self.compare(plan, source, Blocks(source, chunks), anchors, budget)

    def test_sparse_and_odd_spare_depth(self):
        a = np.zeros((21, 70, 129), np.uint8)
        a[0] = a[-1] = 255  # Always outside the selected slab.
        a[2, 3, 128] = 1    # Only selected in forward order.
        a[18, 2, 65] = 1    # Only selected in reverse order.
        # The first window stays blank despite a neighbouring 1 in the same tile.
        origins = [(0, 0), (0, 2), (0, 128), (0, 65), (4, 65), (69, 128)]
        for reverse in (False, True):
            stats = self.compare(Plan(a.shape, 9.6, reverse), a,
                                 Blocks(a, (4, 96, 96)), origins, 16*70*96)
            self.assertEqual(stats["active"], 2)

    def test_fine_input_includes_both_output_margins(self):
        a = np.zeros((67, 5, 6), np.uint8)
        for reverse in (False, True):
            plan = Plan(a.shape, 2.4, reverse)
            for z in (plan.begin, plan.begin + plan.depth - 1):
                a.fill(0)
                a[z, 0, 0] = 1
                stats = self.compare(plan, a, a, [(0, 0), (1, 0)], a.nbytes)
                self.assertEqual(stats["active"], 1)

    def test_byte_lru_and_logical_counters(self):
        src = Blocks(np.ones((21, 68, 194), np.uint8), (6, 64, 64))
        plan = Plan(src.shape, 9.6, True)
        full, edge = 16*64*64, 16*4*2
        reader = TileReader(plan, src, cache_bytes=2*full)
        out = np.empty((16, 64, 64), np.uint8)
        # Reusing A in A B A C B makes B the first eviction.
        for y, x in [(0, 0), (0, 64), (0, 0), (0, 128), (0, 64), (64, 192)]:
            self.assertIs(reader.copy(y, x, out), True)
        expected = [(slice(3, 19), slice(0, 64), slice(x, x+64)) for x in (0, 64, 128, 64)]
        expected.append((slice(3, 19), slice(64, 68), slice(192, 194)))
        self.assertEqual(src.calls, expected)
        self.assertEqual(reader.stats(), dict(
            copies=6, active=6, copied_bytes=5*full+edge, padding_bytes=full-edge,
            tile_shape=[16, 64, 64], source_chunks=[6, 64, 64], tile_reads=5,
            read_bytes=4*full+edge, chunk_touches=20, cache_hits=1, cache_evictions=3,
            cache_tiles=2, cache_bytes=full+edge, cache_peak_bytes=2*full,
            cache_limit_bytes=2*full, failed=False,
        ))

    def test_far_origin_reads_only_intersecting_tiles(self):
        class Virtual:
            shape, chunks, dtype = (17, 10**7, 10**7), (5, 31, 43), np.dtype("u1")

            def __getitem__(self, index):
                self.calls.append(index)
                shape = tuple(s.stop - s.start for s in index)
                if shape[1] > 31 or shape[2] > 43:
                    raise AssertionError("oversized read")
                return np.zeros(shape, dtype="u1")

        src = Virtual()
        src.calls = []
        y, x = 9_996_721, 9_999_933
        expected = [(slice(0, 16), slice(t, t+31), slice(l, min(10**7, l+43)))
                    for t in range(y//31*31, y+64, 31)
                    for l in range(x//43*43, x+64, 43)]
        reader = TileReader(Plan(src.shape, 9.6), src, cache_bytes=len(expected)*16*31*43)
        for _ in range(2):
            self.assertIs(reader.copy(y, x, np.empty((16, 64, 64), np.uint8)), False)
        self.assertEqual(src.calls, expected)
        self.assertEqual(reader.stats()["cache_hits"], len(expected))

    def test_backend_scratch_reuse_and_strided_output(self):
        class ReusesBuffer(Blocks):
            def __getitem__(self, index):
                self.buffer[...] = super().__getitem__(index)
                return self.buffer

        a = np.ones((16, 64, 128), np.uint8)
        a[:, :, 64:] = 2
        src = ReusesBuffer(a, (5, 64, 64))
        src.buffer = np.empty((16, 64, 64), np.uint8)
        reader = TileReader(Plan(a.shape, 9.6), src, cache_bytes=a.nbytes)
        storage = np.full_like(a, 247)
        out = storage[:, :, ::2]
        for x in (0, 64, 0):
            self.assertIs(reader.copy(0, x, out), True)
            self.assertTrue(np.array_equal(out, a[:, :, x:x+64]))
        self.assertTrue((storage[:, :, 1::2] == 247).all())
        self.assertEqual(len(src.calls), 2)
        self.assertEqual(reader.stats()["cache_hits"], 1)

    def test_memmap_and_numpy_default_grid(self):
        a = np.arange(19*83*111, dtype=np.uint8).reshape(19, 83, 111)
        plan = Plan(a.shape, 9.6, True)
        with TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            path = Path(tmp) / "generated.npy"
            np.save(path, a)
            mm = np.load(path, mmap_mode="r", allow_pickle=False)
            stats = self.compare(plan, a, mm, [(19, 47), (0, 0), (75, 109)], 16*64*64)
            del mm
        self.assertEqual(stats["tile_shape"], [16, 64, 64])
        self.assertIsNone(stats["chunk_touches"])

    @unittest.skipUnless(find_spec("zarr"), "optional Zarr integration")
    def test_uncompressed_in_memory_zarr_v2(self):
        import zarr
        a = np.zeros((21, 73, 130), np.uint8)
        a[3:19, 12:43, 51:67] = np.arange(16, dtype=np.uint8)[:, None, None]
        src = zarr.create_array(store=zarr.storage.MemoryStore(), zarr_format=2,
                                dtype=a.dtype, shape=a.shape, chunks=(5, 31, 38),
                                compressors=None, fill_value=0)
        src[:, 12:43, 51:67] = a[:, 12:43, 51:67]
        for reverse in (False, True):
            self.compare(Plan(a.shape, 9.6, reverse), a, src,
                         [(10, 35), (0, 0), (54, 91), (0, 66)], 16*31*38)

    def test_invalid_requests_do_no_io(self):
        src = Blocks(np.zeros((17, 8, 9), np.uint8), (4, 8, 9))
        plan = Plan(src.shape, 9.6)
        budget = 16*8*9
        for cap in (True, -1, 0, budget-1, 1.5, 2**63):
            with self.assertRaises(ValueError):
                TileReader(plan, src, cache_bytes=cap)
        for bad in (src.data[:, :, :8], src.data.astype(np.uint16), np.ma.array(src.data)):
            with self.assertRaises(ValueError):
                TileReader(plan, bad, cache_bytes=budget)
        for chunks in ((5, 4), (1, 3, 0), (3, 8, 4.5), (True, 1, 2)):
            with self.assertRaises(ValueError):
                TileReader(plan, Blocks(src.data, chunks), cache_bytes=budget)
        reader = TileReader(plan, src, cache_bytes=budget)
        out = np.full((16, 64, 64), 247, np.uint8)
        for y, x in ((-1, 0), (0, -1), (8, 0), (0, 9), (0.0, 0), (0, True)):
            with self.assertRaises(ValueError):
                reader.copy(y, x, out)
        frozen = out.view()
        frozen.setflags(write=False)
        for bad in (frozen, np.ma.array(out), out[:, :, :-1], out.astype(np.float32)):
            with self.assertRaises(ValueError):
                reader.copy(0, 0, bad)
        self.assertFalse(src.calls)
        self.assertTrue((out == 247).all())
        self.assertIs(reader.copy(0, 0, out), False)
        self.assertFalse(out.any())
        alias = TileReader(Plan(out.shape, 9.6), out, cache_bytes=out.nbytes)
        with self.assertRaises(ValueError):
            alias.copy(0, 0, out)

    def test_second_read_failure_cannot_yield_partial_window(self):
        class Damaged(Blocks):
            def __getitem__(self, index):
                block = super().__getitem__(index)
                if len(self.calls) == 1:
                    return block
                if self.failure == "short":
                    return block[:, :, :-1]
                if self.failure == "dtype":
                    return block.astype(np.float32)
                if self.failure == "masked":
                    return np.ma.array(block)
                raise OSError("simulated unreadable tile")

        for fault in ("short", "dtype", "masked", "exception"):
            src = Damaged(np.ones((17, 64, 64), np.uint8), (4, 64, 32))
            src.failure = fault
            reader = TileReader(Plan(src.shape, 9.6), src, cache_bytes=16*64*64)
            out = np.full((16, 64, 64), 247, np.uint8)
            with self.assertRaises(OSError if fault == "exception" else ValueError):
                reader.copy(0, 0, out)
            self.assertFalse(out.any())
            stats = reader.stats()
            self.assertTrue(stats["failed"])
            self.assertEqual(stats["tile_reads"], 1)
            self.assertEqual(stats["cache_bytes"], 0)
            self.assertEqual(stats["copies"], 0)
            with self.assertRaises(RuntimeError):
                reader.copy(0, 0, out)
            self.assertEqual(len(src.calls), 2)


if __name__ == "__main__":
    unittest.main()
