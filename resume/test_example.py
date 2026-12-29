# SPDX-License-Identifier: MIT
"""Exercise the generated two-step example without a model or subprocess."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image
import zarr

from stream_core import run_rows
from .engine import export
from .example import demo_case, main
from .journal import Journal


class TailStop(Exception):
    """Cooperative interruption immediately after the final commit."""


class ExampleTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(prefix="rows-")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve() / "fresh pair"
        self.work = self.root / "journal"
        self.out = self.root / "generated-pair"

    def phase(self, phase, *, refuse=False, root=None):
        root = self.root if root is None else root
        output, error = StringIO(), StringIO()
        with redirect_stdout(output), redirect_stderr(error):
            status = main([phase, str(root)])
        if refuse:
            self.assertEqual(status, 1)
            self.assertEqual(output.getvalue(), "")
            self.assertTrue(error.getvalue().strip())
            return
        self.assertEqual(status, 0, error.getvalue())
        self.assertEqual(len(output.getvalue().splitlines()), 1)
        record = json.loads(output.getvalue())
        self.assertEqual(record["example"], "hecate-rows-generated-v1")
        self.assertEqual(record["phase"], phase)
        self.assertIs(record["synthetic"], True)
        self.assertIs(record["checkpoint_loaded"], False)
        self.assertEqual(record["committed_rows"], 256 if phase == "begin" else 347)
        self.assertIs(record["pair_verified"], phase == "finish")
        marker = root / (phase.upper() + ".json")
        self.assertEqual(marker.read_bytes(), output.getvalue().encode("ascii"))
        return record

    def pending(self, case, height):
        job = case["job"]
        self.assertFalse(self.out.exists())
        self.assertFalse((self.root / "FINISH.json").exists())
        self.assertTrue((self.work / "rows-v1" / "identity").is_file())
        journal = Journal(self.work, case["registration"], job.shape, job.span)
        self.assertEqual(journal.start, height)

    def test_both_heads_match_uninterrupted_rows(self):
        self.phase("begin")
        case = demo_case()
        self.pending(case, 256)
        self.phase("begin", refuse=True)
        record = self.phase("finish")
        self.assertEqual(record["resumed_from"], 256)
        checks = record["checks"]
        self.assertEqual((checks["scheduled"], checks["calls"], checks["stored_tiles"]),
                         (7, 3, 31))
        # A retired companion still affects group size and slot at X=0, Y=256.
        self.assertEqual((checks["map_u8"], checks["z1_u8"], checks["z16_u8"]), (118, 75, 114))

        # The same toy callback, this time over the unbroken original row stream.
        expected = np.zeros_like(case["volume"])

        def store(z, y, x, slab):
            d, h, w = slab.shape
            expected[z:z+d, y:y+h, x:x+w] = slab

        rows = run_rows(case["job"], case["volume"], case["window"], case["evaluate"], store)
        image = np.stack(list(rows))
        with Image.open(self.out / "image.png") as png:
            self.assertTrue(np.array_equal(np.asarray(png), image))
        vol = zarr.open_array(str(self.out / "volume.zarr"), mode="r", zarr_format=2)
        self.assertEqual(vol.shape, (18, 347, 93))
        self.assertTrue(np.array_equal(vol[:], expected))
        self.assertFalse((self.out / "volume.zarr" / "5.1.0").exists())
        self.phase("finish", refuse=True)

    def test_registration_change_before_next_commit(self):
        self.phase("begin")
        case = demo_case()
        changed = dict(case, registration=dict(case["registration"], altered=True))
        with self.assertRaises(ValueError):
            export(**changed, work=self.work, out=self.out, after_commit=self.fail)
        self.pending(case, 256)

    def test_terminal_journal_is_not_the_begin_state(self):
        self.phase("begin")
        case = demo_case()

        def stop(height):
            self.assertEqual(height, 347)
            raise TailStop

        with self.assertRaises(TailStop):
            export(**case, work=self.work, out=self.out, after_commit=stop)
        self.pending(case, 347)
        self.phase("finish", refuse=True)
        self.pending(case, 347)

    def test_receipt_from_another_identical_example(self):
        other = self.root.parent / "other"
        first = self.phase("begin")
        second = self.phase("begin", root=other)
        self.assertEqual(first["registration_sha256"], second["registration_sha256"])
        self.assertNotEqual(first["prefix_sha256"], second["prefix_sha256"])
        marker = self.root / "BEGIN.json"
        marker.rename(self.root.parent / "original.json")
        marker.write_bytes((other / "BEGIN.json").read_bytes())
        self.phase("finish", refuse=True)
        self.pending(demo_case(), 256)
