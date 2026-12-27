"""Fine-grid paired replay and command-line planning. Generated arrays only."""
from importlib.util import find_spec
import json
import subprocess
import sys
import unittest

import numpy as np

from roi_core import predict
from stream_core import Plan
from test_roi import Chunked, LIMITS, evaluator, expected, full, inputs


FINE = Plan((67, 771, 913), 2.4, reverse=True, batch=2)
# One pixel wide at the upper right. The lower two requests overlap each
# other and straddle the end of the penultimate row of windows at y=768.
BOXES = ((912, 0, 913, 5), (0, 768, 17, 771), (5, 766, 32, 771))


def plan_command(shape, boxes):
    command = [sys.executable, "-B", find_spec("paired_regions").origin, "plan",
               "--spacing-um", "2.4", "--reverse", "--batch-size", "2",
               "--array-mib", "512", "--cache-mib", "8", "--shape", *map(str, shape)]
    for box in boxes:
        command.extend(["--box", *map(str, box)])
    return subprocess.run(command, capture_output=True, text=True, timeout=30)


class SparseFine(unittest.TestCase):
    def test_both_heads_and_original_companions(self):
        data, window = inputs("fine", FINE)
        image, volume, trace = full(FINE, data, window)
        wanted, counters = expected(FINE, BOXES, trace)
        self.assertEqual(len(trace), 21)
        self.assertEqual([g for g, _ in wanted], [
            ((0, 657), (128, 0)), ((512, 0), (512, 128)), ((512, 657), (515, 0)),
        ])
        seen = []
        pairs, stats = predict(FINE, Chunked(data, (7, 113, 97)), BOXES, window,
                               evaluator(window, seen), **LIMITS)
        self.assertEqual({k: stats[k] for k in counters}, counters)
        for (group, actual), (origins, raw) in zip(seen, wanted, strict=True):
            self.assertEqual(group, origins)
            np.testing.assert_array_equal(actual, raw, strict=True)
        for (x0, y0, x1, y1), (flat, deep) in zip(BOXES, pairs, strict=True):
            np.testing.assert_array_equal(flat, image[y0:y1, x0:x1], strict=True)
            np.testing.assert_array_equal(deep, volume[:, y0:y1, x0:x1], strict=True)
            self.assertFalse(deep[:3].any() or deep[65:].any())
            self.assertTrue(deep[3].any() and deep[64].any())

    def test_cli_schedule(self):
        result = plan_command(FINE.shape, BOXES)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads(result.stdout)
        reference = dict(regions=3, scored_z=[3, 65], parent_patches=42, parent_groups=21,
                         touched_groups=3, touched_patches=6, direct_patches=3, companion_patches=3)
        self.assertEqual({k: report[k] for k in reference}, reference)

    def test_cli_rejects_empty_and_oversized_fields(self):
        for shape, box, message in (
            (FINE.shape, (912, 0, 912, 1), "nonempty"),
            ((67, 1, 131073), (0, 0, 131073, 1), "viewer"),
        ):
            with self.subTest(box=box):
                result = plan_command(shape, (box,))
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn(message, result.stderr.strip().splitlines()[-1])
                self.assertFalse(result.stdout.strip())


if __name__ == "__main__":
    unittest.main()
