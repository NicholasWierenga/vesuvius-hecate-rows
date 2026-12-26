"""Tiny generated files only. Run python -B -m unittest test_compare in bench/."""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from numcodecs import Blosc, blosc
from PIL import Image

from compare import compare

HERE = Path(__file__).resolve().parent
CODEC = Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE)


def put(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")


def tile(root, z=2, value=0, edge=False):
    block = np.zeros((1, 256, 256), np.uint8)
    block[0, int(edge), 0] = value
    (root / "volume.zarr" / f"{z}.1.1").write_bytes(CODEC.encode(block))


def png(root, value):
    image = Image.new("L", (257, 257))
    image.putpixel((256, 256), value)
    image.save(root / "image.png")


def make(root, d=16):
    folder = root / "volume.zarr"
    folder.mkdir(parents=True)
    png(root, 7)
    meta = {
        "checkpoint": "synthetic",
        "sampling_um": 9.6 if d == 16 else 2.4,
        "shape_yx": [257, 257],
        "reverse_z": True,
        "central_depth": d,
        "precision": "fp32",
        "stride": 32 if d == 16 else 128,
        "probabilities": "uint8",
    }
    put(root / "image.json", meta)
    put(
        folder / ".zarray",
        {
            "zarr_format": 2,
            "shape": [d + 3, 257, 257],
            "chunks": [1, 256, 256],
            "dtype": "|u1",
            "fill_value": 0,
            "order": "C",
            "filters": None,
            "dimension_separator": ".",
            "compressor": CODEC.get_config(),
        },
    )
    put(
        folder / ".zattrs",
        dict(
            **meta,
            axes=["z", "y", "x"],
            spacing_um=[meta["sampling_um"]] * 3,
            z_order="same as input",
            evaluated_z_interval=[2, 18] if d == 16 else [3, 65],
        ),
    )
    tile(root, 3, 11)


class TestPair(unittest.TestCase):
    def setUp(self):
        blosc.set_nthreads(1)
        work = tempfile.TemporaryDirectory(dir=HERE)
        self.addCleanup(work.cleanup)
        self.a = Path(work.name) / "first"
        self.b = Path(work.name) / "second"
        make(self.a)
        shutil.copytree(self.a, self.b)

    def cli(self, code):
        proc = subprocess.run(
            [sys.executable, "-B", str(HERE / "compare.py"), str(self.a), str(self.b)],
            capture_output=True,
            text=True,
            check=False,
            timeout=20,
            cwd=HERE,
        )
        self.assertEqual(proc.returncode, code, proc.stderr)
        self.assertNotIn(str(self.a.parent), proc.stdout)
        return json.loads(proc.stdout)

    def test_missing_zero_and_padding(self):
        tile(self.a, 2)
        tile(self.b, 4, 102, edge=True)
        result = self.cli(0)
        self.assertTrue(result["ok"])
        self.assertEqual(result["nonempty_arrays"], [2, 2])
        self.assertEqual(result["volume"]["nonzero"], [1, 1])
        self.assertEqual(result["volume"]["one_absent_chunks"], 2)
        self.assertEqual(result["file_digest_mismatches"], 2)

    def test_nonzero_missing_and_changed_png(self):
        png(self.b, 0)
        (self.b / "volume.zarr" / "3.1.1").unlink()
        result = self.cli(1)
        self.assertEqual(result["png"]["changed"], 1)
        self.assertEqual(result["volume"]["changed"], 1)
        self.assertEqual(result["volume"]["max_abs"], 11)
        self.assertEqual(result["nonempty_arrays"], [2, 0])

    def test_invalid_planes_even_if_equal(self):
        for root in (self.a, self.b):
            make(root / "other", 64)
            tile(root / "other", 2, 4)
            tile(root / "other", 65, 5)
        answer = compare(self.a / "other", self.b / "other")
        self.assertFalse(answer["ok"])
        self.assertEqual(answer["volume"]["changed"], 0)
        self.assertEqual(answer["volume"]["outside_interval_nonzero_planes"], [2, 2])

    def test_metadata_text_and_semantics(self):
        p = self.b / "volume.zarr" / ".zattrs"
        attrs = json.loads(p.read_text())
        p.write_text(json.dumps(attrs, indent=2), encoding="utf-8")
        result = compare(self.a, self.b)
        self.assertTrue(result["ok"])
        self.assertEqual(result["metadata_digest_mismatches"], 1)
        put(p, {**attrs, "extra": 1})
        self.assertFalse(compare(self.a, self.b)["ok"])
        put(p, {**attrs, "evaluated_z_interval": [1, 17]})
        with self.assertRaises(ValueError):
            compare(self.a, self.b)

    def test_broken_compressed_data(self):
        (self.b / "volume.zarr" / "3.1.1").write_bytes(b"short")
        self.assertFalse(self.cli(2)["ok"])


if __name__ == "__main__":
    unittest.main()
