"""Generated geometry only. Put stream_core.py on PYTHONPATH to run standalone."""

from itertools import islice
from random import Random
from types import SimpleNamespace
import unittest

from stream_core import Plan

if __package__:
    from .grid import counts, groups, validate_boxes
else:
    from grid import counts, groups, validate_boxes


def exhaustive(plan, boxes):
    """Filter actual Plan.groups by direct intersection of clipped rectangles."""
    _, height, width = plan.shape
    result = []
    positions = batches = 0
    for index, group in enumerate(plan.groups()):
        positions += len(group)
        batches += 1
        slots = []
        for y, x in group:
            right, bottom = min(width, x + plan.side), min(height, y + plan.side)
            slots.append(tuple(
                i for i, (x0, y0, x1, y1) in enumerate(boxes)
                if max(x0, x) < min(x1, right) and max(y0, y) < min(y1, bottom)
            ))
        if any(slots):
            result.append((index, group, tuple(slots)))
    return (positions, batches), result


class GridTests(unittest.TestCase):
    def check_exhaustive(self, plan, boxes):
        totals, expected = exhaustive(plan, boxes)
        self.assertEqual(counts(plan), totals)
        self.assertEqual(list(groups(plan, boxes)), expected)

    def test_cross_row_companions_shifted_tail_and_duplicates(self):
        plan = Plan((17, 128, 193), 9.6, reverse=True, stride=64, batch=3)
        left = (0, 64, 1, 65)
        self.assertEqual(counts(plan), (8, 3))
        self.assertEqual(list(groups(plan, (left,))), [
            (1, ((0, 129), (64, 0), (64, 64)), ((), (0,), ())),
        ])
        boxes = ((127, 0, 130, 1), left, (191, 127, 192, 128), left)
        self.assertEqual(list(groups(plan, boxes)), [
            (0, ((0, 0), (0, 64), (0, 128)), ((), (0,), (0,))),
            (1, ((0, 129), (64, 0), (64, 64)), ((0,), (1, 3), ())),
            (2, ((64, 128), (64, 129)), ((2,), (2,))),
        ])

    def test_every_stride_and_half_open_boundaries(self):
        for p, spacing in ((64, 9.6), (256, 2.4)):
            for step in range(1, p + 1):
                for extra in sorted({0, 1, step - 1}):
                    n = p + 2 * step + extra
                    for height, width in ((1, n), (n, 1)):
                        plan = Plan((p // 4, height, width), spacing, stride=step, batch=3)
                        # Probe both sides of every patch edge including the shifted end.
                        edges = {v for a in plan.starts(n) for v in (a, a + p)}
                        pixels = sorted({i for v in edges for i in (v - 1, v) if 0 <= i < n})
                        boxes = tuple((i, 0, i + 1, 1) if height == 1 else (0, i, 1, i + 1)
                                      for i in pixels)
                        with self.subTest(plan=plan):
                            self.check_exhaustive(plan, boxes)

    def test_seeded_rectangles(self):
        rng = Random(680129)

        def interval(size):
            return sorted(rng.sample(range(size + 1), 2))

        for case in range(2048):
            p, spacing = rng.choice(((64, 9.596), (256, 2.399)))
            stride = rng.choice((None, 1, p, p - 1, rng.randint(1, p)))
            step = stride or p // 2
            h, w = (rng.choice((1, p - 1, p, p + 1, p + rng.randint(2, 10 * step)))
                    for _ in range(2))
            plan = Plan((p // 4 + rng.randrange(9), h, w), spacing,
                        reverse=bool(case % 2), stride=stride, batch=rng.randint(1, 17))
            boxes = []
            for _ in range(rng.randint(1, 10)):
                x0, x1 = interval(w)
                y0, y1 = interval(h)
                boxes.append((x0, y0, x1, y1))
            if case % 3 == 0:
                boxes.append(rng.choice(boxes))
            if case % 5 == 0:
                boxes.append((0, 0, w, h))
            with self.subTest(case=case, plan=plan):
                self.check_exhaustive(plan, tuple(boxes))

    def test_sparse_islands(self):
        rng = Random(680130)
        for case in range(128):
            p, spacing = rng.choice(((64, 9.6), (256, 2.4)))
            step = rng.randint(p // 2, p)
            h, w = (p + rng.randint(10 * step, 35 * step) for _ in range(2))
            plan = Plan((p // 4, h, w), spacing, stride=step, batch=rng.randint(1, 13))
            boxes = []
            for _ in range(rng.randint(2, 5)):
                x, y = rng.randrange(w), rng.randrange(h)
                boxes.append((x, y, min(w, x + rng.randint(1, 9)), min(h, y + rng.randint(1, 9))))
            with self.subTest(case=case, plan=plan):
                self.check_exhaustive(plan, tuple(boxes))

    def test_dense_overlap_and_many_recipients(self):
        # Each interior pixel belongs to 256 * 256 patches at unit stride.
        plan = Plan((64, 515, 517), 2.4, stride=1, batch=31)
        self.check_exhaustive(plan, ((255, 255, 256, 256), (256, 256, 257, 257),
                                     (0, 0, 1, 1), (516, 514, 517, 515)))
        small = Plan((16, 128, 192), 9.6, batch=7)
        self.check_exhaustive(small, ((0, 0, 192, 128),) * 1025)

    def test_large_sparse_and_lazy_dense_prefix(self):
        delta = 10**12
        n = delta + 64
        plan = Plan((16, n, n), 9.6, stride=1, batch=8)
        total = (delta + 1) ** 2
        self.assertEqual(counts(plan), (total, total // 8 + 1))
        corner = (n - 1, n - 1, n, n)
        self.assertEqual(list(groups(plan, (corner, (0, 0, 1, 1), corner))), [
            (0, tuple((0, i) for i in range(8)), ((1,),) + ((),) * 7),
            (total // 8, ((delta, delta),), ((0, 2),)),
        ])
        dense = groups(plan, ((0, 0, n, n),))
        self.assertEqual(list(islice(dense, 2)), [
            (k, tuple((0, x) for x in range(8 * k, 8 * k + 8)), ((0,),) * 8)
            for k in range(2)
        ])

    def test_validation_is_eager(self):
        plan = Plan((16, 5, 8), 9.6)
        good = ((0, 0, 8, 5),)
        self.assertIs(validate_boxes(plan, good), good)
        invalid = [
            None, (), list(good), (list(good[0]),), ((0, 0, 1),), ((0, 0, 1, 1, 1),),
            ((False, 0, 1, 1),), ((0, 0, 1.0, 1),), ((0, 0, 1, "1"),),
            ((-1, 0, 2, 1),), ((0, -1, 2, 1),), ((0, 0, 9, 5),), ((0, 0, 1, 6),),
            ((1, 0, 1, 1),), ((0, 1, 1, 1),), ((2, 0, 1, 1),), good + ((0, 2, 1, 1),),
        ]
        for boxes in invalid:
            for operation in (validate_boxes, groups):
                with self.subTest(boxes=boxes, operation=operation), self.assertRaises(ValueError):
                    operation(plan, boxes)

    def test_invalid_layout(self):
        valid = dict(shape=(16, 5, 8), side=64, step=32, batch=1)
        for invalid in (dict(shape=(16, 0, 8)), dict(shape=(16, 5.0, 8)),
                        dict(side=False), dict(step=0), dict(step=65),
                        dict(step=1.0), dict(batch=0), dict(batch=True)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                counts(SimpleNamespace(**(valid | invalid)))


if __name__ == "__main__":
    unittest.main()
