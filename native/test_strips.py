# SPDX-License-Identifier: MIT
"""Planning checks for the native field. No model, arrays or GPU."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from itertools import batched, product
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import strips as s
from cores import Invalid


class StripTests(unittest.TestCase):
    def test_default(self):
        p = s.describe()
        self.assertEqual((p["pieces"], p["input_rows"], p["windows"]), (14, 19674, 23100))
        self.assertEqual(p["groups_needed_twice"], 1079)
        self.assertEqual(p["strips"][0]["keep_y"], [0, 1280])
        self.assertEqual(p["strips"][-1]["local_y"], [256, 1370])
        for i, row in enumerate(p["strips"]):
            self.assertEqual(row["windows"], 1650)
            self.assertEqual(row["input_y"], [1024 * i, min(1024 * i + 1408, s.H)])
            self.assertLessEqual(row["peak_map_bytes"], 8 * 1024**3)

    def test_too_small(self):
        for value in (0, -1, 1, True, 3000, 8192.0):
            with self.assertRaises(Invalid):
                s.describe("paired", value)
        with self.assertRaises(Invalid):
            s.describe("unknown", 8192)

    def test_repeated_options(self):
        for args in (["--map-mib", "3433", "--map-mib=8192"],
                     ["--method=paired", "--method", "stock", "--map-mib", "3400"],
                     ["--json", "--json"]):
            out, err = StringIO(), StringIO()
            with patch.object(sys, "argv", ["strips.py", *args]), redirect_stderr(err), redirect_stdout(out):
                with self.assertRaises(SystemExit) as refusal:
                    s.main()
            self.assertEqual(refusal.exception.code, 2)
            self.assertIn("only once", err.getvalue())
            self.assertEqual(out.getvalue(), "")

    def test_shifted_tail(self):
        # A 38-row saving on the final piece changes the piece count here.
        self.assertEqual(len(list(s.bands(1881))), 12)
        parts = list(s.bands(1882))
        self.assertEqual(len(parts), 11)
        self.assertEqual(parts[-1].stop - parts[-1].start, 1882)
        self.assertEqual(tuple(s.starts(1882))[-2:], (1536, 1626))

    def test_thresholds(self):
        for mode, rate, visits in (("paired", 265, 1), ("stock", 260, 2)):
            for height, before, after in ((1664, 14, 12), (1882, 12, 11), (14682, 2, 1)):
                threshold = (rate * 21231 * height + s.MIB - 1) // s.MIB
                p = s.describe(mode, threshold)
                self.assertEqual(s.describe(mode, threshold - 1)["pieces"], before)
                self.assertEqual(p["pieces"], after)
                self.assertEqual(p["traversals_per_input"], visits)
                self.assertEqual(p["peak_map_bytes"], height * 21231 * rate)
                self.assertEqual(p["input_rows"], s.H + 384 * (after - 1))
                self.assertEqual(p["extra_windows"], 330 * (after - 1))

    def test_spatial_overlap_is_not_enough(self):
        # Cold-starting at Y=1152 includes every contributing patch in the core.
        # It also switches odd/even row parity in the 165-column schedule.
        b = s.Band("shift", 1152, 2560, 1280, 2432)
        relevant = lambda y: y < b.hi and y + 256 > b.lo
        global_y = [y for y in s.starts(s.H) if relevant(y)]
        local_y = [b.start + y for y in s.starts(b.stop - b.start) if relevant(b.start + y)]
        self.assertEqual(global_y, local_y)
        with self.assertRaises(ValueError):
            list(s.group_pairs(b, s.H, s.W))

    def test_same_counts_different_groups(self):
        # An invented source has just one supported XY column on the tail.
        def active(offset):
            ys = [offset + y for y in s.starts(s.H - offset)]
            slots = product(ys, s.starts(s.W))
            selected = []
            for pair in batched(slots, 2):
                hits = [(y, x) for y, x in pair if y <= 14490 < y + 256 and x <= 21039 < x + 256]
                if hits:
                    selected.append(hits)
            return selected

        full, shortened = active(0), active(13952)
        self.assertEqual(full, active(13824))
        self.assertEqual([len(x) for x in full], [1, 1, 2])
        self.assertEqual([len(x) for x in shortened], [2, 1, 1])
        self.assertEqual(sum(full, []), sum(shortened, []))

    def test_interior_points(self):
        xs = s.starts(s.W)
        self.assertEqual(len(xs), 165)
        self.assertEqual([x for x in xs if x < 21039 < x + 255], [20864, 20975])
        ys = s.starts(s.H)
        for j in range(1, 57):
            y = 256 * j
            self.assertEqual([a for a in ys if a < y + 64 < a + 255], [y - 128, y])
            idx = ys.index(y) * len(xs) + xs.index(20975)
            self.assertEqual(idx % 2, 0)
            row, col = divmod(idx + 1, len(xs))
            self.assertEqual((ys[row], xs[col]), (min(y + 128, 14426), 0))


if __name__ == "__main__":
    unittest.main()
