"""Generated headers and integer arithmetic only. Run python -B -m unittest -v test_plan."""

from io import BytesIO
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import plan_memory as planner


class PlannerTests(unittest.TestCase):
    def test_reference_sizes(self):
        # Spacing, ZYX, batch, scratch, S main, S planned, dense main, carry main (MiB).
        rows = [
            (2.399, (109, 4096, 4096), 2, 4240, 319, 551, 4159, 385),
            (9.596, (21, 3072, 3072), 8, 657, 26.25, 47.96875, 660.75, 61.5),
        ]
        for spacing, shape, batch, *expected in rows:
            with self.subTest(spacing=spacing):
                info = planner.plan(shape, spacing, chunk_y=128, batch=batch)
                names = ("paired_cli_logical_scratch", "stream_main",
                         "stream_planned_arrays", "dense_main", "carry_main")
                self.assertEqual([info["bytes"][key] for key in names],
                                 [int(value * 2**20) for value in expected])
        self.assertEqual(info["bytes"]["dense_planned_arrays"], 720928768)

    def test_narrow_and_shifted_tails(self):
        # Explicitly enumerate the legal origins instead of using the period shortcut.
        for p, spacing in ((256, 2.4), (64, 9.6)):
            for h, step in ((1, 1), (256, p), (256+p-1, p//2),
                            (513, 61), (1000003, p-1)):
                with self.subTest(height=h, side=p):
                    end = max(0, h-p)
                    ys = list(range(0, end, step)) + [end]
                    spill = max([0] + [min(y+p, h) - 256*(y//256+1) for y in ys])
                    info = planner.plan((p//4, h, 1), spacing, stride=step)
                    self.assertEqual(info["carry_overlap_rows"], spill)
                    self.assertLess(spill, p)
                    if h == 256+p-1:
                        self.assertEqual(spill, p-1)

    def test_odd_reverse_and_padded_output(self):
        info = planner.plan((21, 257, 1), 9.6, reverse=True)
        self.assertEqual(tuple(info["evaluated_z_interval"]), (3, 19))
        self.assertEqual(info["max_stored_plane_chunks"], 32)
        self.assertEqual(info["bytes"]["volume_max_padded_uncompressed"], 32 * 65536)
        self.assertEqual(info["bytes"]["volume_logical_uncompressed"], 21 * 257)
        self.assertEqual(info["carry_buffers_bytes"]["output_tile"], 16 * 256)
        self.assertEqual(info["reader_rows"], 64)

    def test_invalid_dimensions_and_types(self):
        for shape in ((64, 4), (64, 5, True), ("64", 5, 8), (64, 5.0, 8),
                      (63, 20, 10), (64, 0, 8), (64, 8, 2**63)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                planner.plan(shape, 2.4)
        for options in (dict(chunk_y=True), dict(chunk_y=-1), dict(chunk_y=1.25),
                        dict(stride=0), dict(stride=65), dict(batch=0)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                planner.plan((17, 1, 1), 9.6, **options)

    def test_header_only_npy(self):
        class NoPayload(BytesIO):
            def read(self, n=-1):
                if not 0 <= n <= len(self.getvalue()) - self.tell():
                    raise AssertionError("Attempt to read past the synthetic header")
                return super().read(n)

        for make_header in (np.lib.format.write_array_header_1_0,
                            np.lib.format.write_array_header_2_0):
            for dtype in ("|u1", "<f4"):
                header = BytesIO()
                shape = (67, 513, 301)
                make_header(header, dict(descr=dtype, fortran_order=False, shape=shape))
                with (
                    self.subTest(version=make_header.__name__, dtype=dtype),
                    patch.object(Path, "is_file", return_value=True),
                    patch.object(Path, "open", return_value=NoPayload(header.getvalue())),
                ):
                    if dtype == "|u1":
                        self.assertEqual(planner.inspect_header("only.npy"), (shape, None, "npy"))
                    else:
                        with self.assertRaises(ValueError):
                            planner.inspect_header("only.npy")

    def test_group_header_only_and_size_limit(self):
        root = Path("generated.zarr")
        meta = dict(zarr_format=2, shape=[20, 31, 42], chunks=[5, 7, 8], dtype="|u1")
        data = json.dumps(meta).encode()
        for child in (None, "level"):
            with (
                self.subTest(child=child),
                patch.object(Path, "is_file", return_value=False),
                patch.object(Path, "open", autospec=True, return_value=BytesIO(data)) as opened,
            ):
                self.assertEqual(planner.inspect_header(root, child), ((20, 31, 42), 7, "zarr_v2"))
                opened.assert_called_once_with(root / (child or "0") / ".zarray", "rb")
        # Valid JSON padded to one byte past the explicit metadata ceiling.
        with patch.object(Path, "open", return_value=BytesIO(data.ljust(65537))):
            with self.assertRaisesRegex(ValueError, "oversized"):
                planner.inspect_header(root, "0")


if __name__ == "__main__":
    unittest.main()
