"""Generated CPU controls. From the checkout run python -B carry_case/test_c.py."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from carry_case import c_worker
import stream_core


class Generated:
    """In-memory ZYX source recording the exact selected chunk rows."""

    chunks = (109, 128, 128)
    dtype = np.dtype("u1")

    def __init__(self, values):
        self.values = values
        self.values.flags.writeable = False
        self.shape = values.shape
        self.reads = []

    def __getitem__(self, key):
        self.reads.append(tuple(s.indices(n) for s, n in zip(key, self.shape, strict=True)))
        return self.values[key]


class TestCarryBinding(unittest.TestCase):
    def exercise(self, module, values, reverse, span, batches, blocks):
        _, height, width = values.shape
        source = Generated(values)
        job = module.Plan(values.shape, 2.399, reverse=reverse, batch=2)
        self.assertEqual(job.span, span)
        self.assertEqual(job.step, 128)
        window = np.ones((256, 256), dtype=np.float32)
        window[:, 128:] *= 3
        window[128:, :] *= 2
        calls, writes, payload = [], [], []
        stats = {"arrays": job.payload(128)}
        z0, z1 = span

        def evaluate(origins, raw):
            self.assertEqual(origins, batches[len(calls)])
            calls.append(origins)
            self.assertEqual(raw.shape, (len(origins), 64, 256, 256))
            for i, (y, x) in enumerate(origins):
                patch = values[z0-1:z1+1, y:y+256, x:x+256]
                if reverse:
                    patch = patch[::-1]
                h, w = patch.shape[-2:]
                np.testing.assert_array_equal(raw[i, :, :h, :w], patch, strict=True)
                self.assertFalse(raw[i, :, h:, :].any())
                self.assertFalse(raw[i, :, :, w:].any())
            # Deliberately emit a constant in active windows, even over local
            # zeros. This exposes loss of a skipped window's denominator.
            flat = np.broadcast_to(window * np.float32(0.5), (len(origins), 256, 256))
            deep = raw.astype(np.float32)
            deep *= np.float32(1 / 256)
            deep *= window
            return flat, deep

        def save(z, y, x, slab):
            self.assertEqual((z, y, x, slab.shape), blocks[len(writes)])
            self.assertEqual(slab.dtype, np.uint8)
            writes.append((z, y, x, slab.shape))
            # The fixture codes physical Z as z+1. Values below 128 survive
            # round(value * 255/256) unchanged, even after overlap blending.
            target = values[z0:z1, y:y+256, x:x+256]
            np.testing.assert_array_equal(slab, target, strict=True)
            payload.append(slab.tobytes())

        png = np.stack(list(module.run_rows(job, source, window, evaluate, save, stats)))
        self.assertEqual(png.shape, (height, width))
        self.assertEqual(png.dtype, np.uint8)
        self.assertEqual(calls, batches)
        self.assertEqual(writes, blocks)
        self.assertEqual(source.reads, [
            ((z0-1, z1+1, 1), (y, min(height, y+128), 1), (0, width, 1))
            for y in range(0, height, 128)
        ])
        self.assertEqual(stats["calls"], len(calls))
        self.assertEqual(stats["active"], sum(map(len, calls)))
        self.assertEqual(stats["stripes_read"], len(source.reads))
        self.assertEqual(stats["evaluated_chunks"], 62 * len(writes))
        return png, payload, stats

    def test_fine_strip_spill_and_partial_right_edge(self):
        # Preserve the locked strip's 83-column terminal hop and 211-column
        # last output tile. Only the first of the nine windows is empty.
        values = np.zeros((109, 512, 467), dtype=np.uint8)
        level = np.arange(1, 110, dtype=np.uint8)[:, None, None]
        values[:, :, 256:] = level
        values[:, 256:, :] = level
        values[:, 347, 460] += 7
        batches = [
            ((0, 128),),
            ((0, 211), (128, 0)),
            ((128, 128), (128, 211)),
            ((256, 0), (256, 128)),
            ((256, 211),),
        ]
        blocks = [(23, y, x, (62, 256, w)) for y in (0, 256) for x, w in ((0, 256), (256, 211))]
        args = (values, False, (23, 85), batches, blocks)
        png_s, data_s, s = self.exercise(stream_core, *args)
        png_c, data_c, c = self.exercise(c_worker, *args)
        np.testing.assert_array_equal(png_c, png_s, strict=True)
        self.assertTrue(data_s == data_c, "ordered 3D payload bytes differ")
        self.assertEqual((int(png_c[0, 0]), int(png_c[0, 128]), int(png_c[-1, -1])), (0, 32, 128))
        self.assertEqual((s["total"], c["total"]), (9, 9))
        self.assertEqual(c["carry_tail_rows"], 128)
        self.assertEqual(c["accumulator_bytes"], 4 * 64 * 384 * 467)
        self.assertEqual(c["pending_bytes"], 256 * 467 + 62 * 256 * 256)
        self.assertEqual(s["accumulator_bytes"], 4 * 64 * 256 * 467)
        self.assertEqual(s["pending_bytes"], 63 * 256 * 467)
        for stats in (s, c):
            self.assertEqual(stats["arrays"]["blend"], stats["accumulator_bytes"])
            self.assertEqual(stats["arrays"]["pending"], stats["pending_bytes"])

    def test_reverse_odd_depth_and_two_axis_padding(self):
        # Reverse before selecting the center shifts both endpoints by one.
        values = np.zeros((109, 3, 2), dtype=np.uint8)
        values[:, 2, 1] = np.arange(1, 110, dtype=np.uint8)
        for module in (stream_core, c_worker):
            with self.subTest(runner=module.__name__):
                png, _, stats = self.exercise(
                    module, values, True, (24, 86),
                    [((0, 0),)], [(24, 0, 0, (62, 3, 2))],
                )
                np.testing.assert_array_equal(png, np.full((3, 2), 128, np.uint8), strict=True)
                self.assertEqual(stats["total"], 1)


if __name__ == "__main__":
    unittest.main()
