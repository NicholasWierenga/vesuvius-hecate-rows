"""Generated paired ROI checks. Run python -B -m unittest -v test_roi with
stream_core and roi_core on the Python path. No model or data files required.
"""
from dataclasses import replace
import unittest

import numpy as np

from roi_core import predict
from stream_core import Plan, run_rows


LIMITS = dict(cache_bytes=8 * 2**20, array_mib=512)
CROSS = Plan((21, 259, 513), 9.6, reverse=True, stride=29, batch=5)

# Name, original plan, native XY requests, optional simulated input chunks.
CASES = (
    ("across_rows", CROSS,
     ((510, 0, 513, 1), (245, 246, 282, 259), (255, 239, 277, 257),
      (0, 258, 1, 259), (245, 246, 282, 259), (512, 258, 513, 259)), (5, 77, 113)),
    ("mixed", Plan((19, 64, 449), 9.6, batch=4),
     ((448, 63, 449, 64), (40, 0, 48, 64), (98, 1, 105, 2),
      (172, 0, 176, 19), (353, 30, 385, 40)), (3, 31, 73)),
    ("one_row", Plan((17, 1, 9), 9.6, reverse=True, stride=1, batch=8),
     ((8, 0, 9, 1), (0, 0, 9, 1), (0, 0, 1, 1)), None),
    ("one_column", Plan((21, 529, 1), 9.6, stride=63, batch=4),
     ((0, 259, 1, 529), (0, 244, 1, 266)), (32, 71, 8)),
    ("many_ties", Plan((16, 68, 71), 9.6, stride=1, batch=3),
     ((4, 6, 68, 64), (0, 0, 71, 68)), None),
    ("outside_z", Plan((69, 19, 31), 2.4, reverse=True, batch=2),
     ((0, 0, 31, 19), (1, 1, 3, 18)), (7, 32, 100)),
    ("margins", Plan((69, 259, 513), 2.4, reverse=True, batch=3),
     ((510, 0, 513, 1), (111, 14, 376, 15), (210, 254, 315, 259)), (11, 127, 137)),
    ("padded", Plan((64, 93, 275), 2.4, stride=256),
     ((18, 17, 275, 19), (0, 0, 1, 1)), None),
)


class Chunked:
    def __init__(self, data, chunks):
        self.shape, self.dtype, self.chunks = data.shape, data.dtype, chunks
        self.data = data
        self.reads = 0

    def __getitem__(self, pieces):
        self.reads += 1
        return self.data[pieces].copy()


def inputs(name, plan):
    rng = np.random.default_rng(9217)
    window = rng.uniform(.003, 1., (plan.side, plan.side)).astype(np.float32)
    data = rng.integers(0, 256, size=plan.shape, dtype=np.uint8)
    if name == "mixed":
        # First group active at x=0,64,96 only. Two subsequent groups have
        # active companions but *only blank* contributors. Final group is short.
        data.fill(0)
        data[:, :, [0, 120, 285, 448]] = 183
    elif name == "outside_z":
        data[:, :, :] = 0
        data[[0, -1]] = 101
    window.flags.writeable = data.flags.writeable = False
    return data, window


def evaluator(window, trace, offset=(0, 0)):
    """A stateless pair of weighted heads sensitive to batch, slot, Z and position."""
    def evaluate(origins, raw):
        trace.append((origins, raw.copy()))
        y0, x0 = offset
        coords = [(y + y0, x + x0) for y, x in origins]
        batch = 47 * len(coords) + sum(
            (i+1) * (7*y + 3*x + int(raw[i, 0, 0, 0])) for i, (y, x) in enumerate(coords)
        )
        surface = raw[:, -1].astype(np.float32) * np.float32(.5 / 255)
        planes = raw.astype(np.float32)
        planes *= np.float32(.4 / 255)
        planes += np.linspace(.025, .18, raw.shape[1], dtype=np.float32)[:, None, None]
        for i, (y, x) in enumerate(coords):
            bias = np.float32((15 + (37*y + 17*x + 11*i + batch) % 89) / 255)
            surface[i] += bias
            planes[i] += bias
            # Coincident half-byte targets make rounding sensitive to blend order.
            surface[i, :, (-x) % 13::13] = np.float32(126.5 / 255)
            planes[i, :, :, (-x) % 13::13] = np.float32(121.5 / 255)
        surface *= window
        planes *= window
        return surface, planes
    return evaluate


def full(plan, data, window, offset=(0, 0)):
    volume = np.zeros(plan.shape, dtype=np.uint8)
    trace = []

    def write(z, y, x, slab):
        d, h, w = slab.shape
        volume[z:z+d, y:y+h, x:x+w] = slab

    rows = run_rows(plan, data, window, evaluator(window, trace, offset), write)
    return np.stack(list(rows)), volume, trace


def expected(plan, boxes, trace):
    """Exhaust the original plan and query a pixel mask, independent of ROI scheduling."""
    mask = np.zeros(plan.shape[1:], dtype=bool)
    for x0, y0, x1, y1 in boxes:
        mask[y0:y1, x0:x1] = True
    batches = list(plan.groups())
    direct = {(y, x) for group in batches for y, x in group
              if mask[y:y+plan.side, x:x+plan.side].any()}
    touched = [group for group in batches if direct.intersection(group)]
    needed = [(group, raw) for group, raw in trace if direct.intersection(group)]
    patches = sum(map(len, touched))
    counters = dict(
        parent_groups=len(batches), parent_patches=sum(map(len, batches)), boxes=len(boxes),
        touched_groups=len(touched), touched_patches=patches, direct_patches=len(direct),
        companion_patches=patches - len(direct), calls=len(needed),
        active_direct=sum(len(direct.intersection(group)) for group, _ in trace),
        evaluated_patches=sum(len(group) for group, _ in needed),
    )
    return needed, counters


class PairedRoi(unittest.TestCase):
    def test_original_batches_and_both_products(self):
        for name, plan, boxes, chunks in CASES:
            with self.subTest(name=name):
                data, window = inputs(name, plan)
                image, volume, trace = full(plan, data, window)
                wanted, counters = expected(plan, boxes, trace)
                source = data if chunks is None else Chunked(data, chunks)
                seen = []
                pairs, stats = predict(plan, source, boxes, window, evaluator(window, seen), **LIMITS)
                self.assertEqual([g for g, _ in seen], [g for g, _ in wanted])
                for (group, got), (_, ref) in zip(seen, wanted, strict=True):
                    np.testing.assert_array_equal(got, ref, strict=True, err_msg=str(group))
                self.assertEqual({key: stats[key] for key in counters}, counters)
                self.assertIsInstance(pairs, list)
                self.assertEqual(len(pairs), len(boxes))
                for (x0, y0, x1, y1), (a, b) in zip(boxes, pairs, strict=True):
                    region = f"XY {(x0, y0, x1, y1)}"
                    np.testing.assert_array_equal(a, image[y0:y1, x0:x1],
                                                  strict=True, err_msg=region)
                    np.testing.assert_array_equal(b, volume[:, y0:y1, x0:x1],
                                                  strict=True, err_msg=region)

    def test_naive_crop_changes_both_products(self):
        data, window = inputs("across_rows", CROSS)
        image, volume, _ = full(CROSS, data, window)
        x, y = 111, 79
        crop = data[:, y:168, x:201]
        # Give the cropped run even the correct absolute origin of each local patch.
        local = replace(CROSS, shape=crop.shape)
        flat, deep, _ = full(local, crop, window, (y, x))
        self.assertTrue(np.any(flat != image[y:168, x:201]))
        self.assertTrue(np.any(deep != volume[:, y:168, x:201]))

    def test_reject_before_read(self):
        plan = Plan((16, 4, 7), 9.6)
        data, window = inputs("small", plan)
        source = Chunked(data, (1, 3, 5))
        trace = []
        valid = (0, 0, 7, 4)
        invalid = (
            (), [valid], (list(valid),), (valid, (0, 1, 2)), ((0., 0, 1, 1),),
            ((False, 0, 1, 1),), ((0, np.int64(0), 1, 1),), ((-1, 0, 1, 1),),
            ((0, 0, 8, 1),), ((0, 0, 1, 5),), ((1, 0, 1, 1),), ((0, 3, 2, 2),),
        )
        for boxes in invalid:
            with self.subTest(boxes=boxes), self.assertRaises(ValueError):
                predict(plan, source, boxes, window, evaluator(window, trace), **LIMITS)
        with self.assertRaises(ValueError):
            predict(plan, source, (valid,), window, evaluator(window, trace),
                    cache_bytes=LIMITS["cache_bytes"], array_mib=1)
        self.assertEqual(source.reads, 0)
        self.assertEqual(trace, [])


if __name__ == "__main__":
    unittest.main()
