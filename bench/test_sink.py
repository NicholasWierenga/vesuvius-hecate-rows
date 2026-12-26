"""Synthetic tests for the file sink, array plan and invalid-input guards."""
from pathlib import Path
import tempfile
import sys
import unittest

import numpy as np
from numcodecs import blosc
import zarr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hecate_rows import Sink, provider
from stream_core import Plan, run_rows


class Storage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        blosc.set_nthreads(1)
        zarr.config.set({"async.concurrency": 2, "threading.max_workers": 2})

    def test_unaligned_edge_and_sparse_chunks(self):
        shape = (21, 259, 257)
        job = Plan(shape, 9.596, reverse=True)
        expected = np.zeros(shape, "u1")
        expected[3, 0, 1] = 88
        expected[18, -1, -1] = 77
        expected[4, -1, 120] = 20
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "volume.zarr"
            sink = Sink(target, job, {"test": 1})
            for y in [0,256]:
                for x in [0,256]:
                    sink.put(3, y, x, expected[3:19, y:y+256, x:x+256])
            self.assertEqual(sink.n, 3)
            disk = zarr.open_array(str(target), mode="r")
            self.assertEqual(disk.attrs["test"], 1)
            self.assertEqual(disk.chunks, (1,256,256))
            np.testing.assert_array_equal(disk[:], expected)
            with self.assertRaises(FileExistsError):
                sink.put(3, 0, 0, expected[3:19, :256, :256])

    def test_rejects_invalid_dimensions_and_pitch(self):
        for opts in ({"spacing": 9.362}, {"spacing": float("nan")}, {"shape":(13,7,2)},
                     {"stride":0}, {"stride":65}, {"batch":0}):
            with self.subTest(opts=opts), self.assertRaises(ValueError):
                Plan(**dict({"shape":(20,100,100),"spacing":9.6},**opts))

    def test_bad_source_and_nonfinite_outputs(self):
        job = Plan((21, 12, 14), 9.6)
        def broken(origin, pixels):
            return (np.full((len(origin),64,64),np.nan,np.float32), np.zeros_like(pixels,np.float32))
        def run(dtype):
            return list(run_rows(job, np.ones(job.shape,dtype), np.ones((64,64),np.float32),
                                 broken, lambda *_: self.fail("premature write")))
        with self.assertRaises(ValueError):
            run("f4")
        with self.assertRaises(FloatingPointError):
            run("u1")

    def test_identity_and_preflight(self):
        with tempfile.TemporaryDirectory() as tmp:
            sentry = Path(tmp) / "hecate.py"
            sentry.write_text("raise RuntimeError('must never execute')", encoding="utf8")
            with self.assertRaises(ValueError):
                provider(sentry)
        for depth, spacing, width in [(109,2.399,4096), (21,9.596,3072)]:
            short = Plan((depth,2048,width),spacing)
            tall = Plan((depth,28080,width),spacing)
            self.assertEqual(short.payload(128), tall.payload(128))


if __name__ == "__main__":
    unittest.main()
