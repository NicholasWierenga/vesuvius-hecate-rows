"""Opt-in native-size output readback on invented data. No worker or model."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zlib

import numpy as np
from numcodecs import Blosc, blosc
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run
import check_result
from test_checks import sample


def chunk(name, payload):
    return (struct.pack(">I", len(payload)) + name + payload
            + struct.pack(">I", zlib.crc32(name + payload)))


def fixture(out, method):
    """One PNG pulse and two sparse edge tiles. The nominal volume is never allocated."""
    _, h, w = check_result.SHAPE
    bundle = out / "bundle"
    volume = bundle / "volume.zarr"
    volume.mkdir(parents=True)
    codec = zlib.compressobj(1)
    blank = b"\x01" + bytes(w)
    with (bundle / "image.png").open("xb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(chunk(b"IHDR", struct.pack(">IIBBBBB", w,h,8,0,0,0,0)))
        for y in range(h):
            body = codec.compress(blank if y else b"\x01\x01\xff" + bytes(w-2))
            if body:
                f.write(chunk(b"IDAT", body))
        f.write(chunk(b"IDAT", codec.flush()))
        f.write(chunk(b"IEND", b""))
    side = dict(checkpoint="hecate_2.4um.pth", shape_yx=[h,w], sampling_um=2.401,
                reverse_z=False, central_depth=64, stride=128, precision="bf16",
                probabilities="uint8 = round(255 * probability); no min-max scaling")
    attrs = dict(side, axes=list("zyx"), z_order="same as input", spacing_um=[2.401]*3,
                 evaluated_z_interval=[23,85], outside_evaluated_z="zero; not evaluated",
                 background="empty CT columns zeroed; no intensity threshold")
    encoder = Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE)
    meta = dict(zarr_format=2, dtype="|u1", order="C", dimension_separator=".",
                compressor=encoder.get_config(), fill_value=0, filters=None,
                shape=[109,h,w], chunks=[1,256,256])
    for p, data in [(bundle/"image.json", side), (volume/".zarray", meta), (volume/".zattrs", attrs)]:
        p.write_text(json.dumps(data), encoding="utf8")
    n = 0
    for key,y,x in [("23.0.0",0,0), ("84.57.82",(h-1)%256,(w-1)%256)]:
        tile = np.zeros((256,256), "u1")
        tile[y,x] = 1
        n += (volume/key).write_bytes(encoder.encode(tile))
    stats = dict(sample(method), active=2, calls=2, chunk_files=2, encoded_bytes=n)
    (out/"stats.json").write_text(json.dumps(stats), encoding="utf8")


class GeneratedOutput(unittest.TestCase):
    def test_readback(self):
        run.check_pin("bench/compare.py", run.PINS["bench/compare.py"])
        self.enterContext(patch("subprocess.Popen", side_effect=AssertionError("no worker")))
        for name in ("check_software", "validate_source", "resources"):
            self.enterContext(patch.object(run, name))
        self.enterContext(patch("job_guard.headroom", return_value=80*2**30))
        old = Image.MAX_IMAGE_PIXELS
        self.addCleanup(blosc.set_nthreads, blosc.get_nthreads())
        blosc.set_nthreads(1)

        def mask(src, shape, guard):
            supported = np.zeros(shape[1:], dtype=bool)
            supported[0, 1 if fault == "map" else 0] = True
            supported[-1, -2 if fault == "volume" else -1] = True
            return supported

        def simulated(cmd, dest, timeout):
            self.assertEqual(cmd[5], method)
            self.assertTrue((dest/"INCOMPLETE").is_file())
            fixture(dest, method)
            if fault == "header":
                with (dest/"bundle"/"image.png").open("r+b") as f:
                    f.seek(22)
                    f.write(b"\0\0")
            if fault == "missing":
                (dest/"bundle"/"volume.zarr"/"23.0.0").unlink()
            return 0

        self.enterContext(patch.object(check_result, "source_mask", side_effect=mask))
        self.enterContext(patch.object(run, "dispatch", side_effect=simulated))
        tmp = Path(self.enterContext(TemporaryDirectory(prefix="generated output test ")))
        src = tmp / "empty & invented"
        src.mkdir()
        for method, fault in (("S",""), ("C",""), ("S","missing"), ("C","header"), ("S","volume"), ("C","map")):
            dest = tmp / (method + " " + (fault or "valid"))
            with self.subTest(method=method, fault=fault), redirect_stdout(StringIO()) as output, redirect_stderr(StringIO()) as err:
                rc = run.main(["--run", method, "--input", str(src), "--expect-sha256", "ab"*32,
                               "--out", str(dest)])
                self.assertEqual(rc, 1 if fault else 0, err.getvalue())
                self.assertEqual((dest/"INCOMPLETE").is_file(), bool(fault))
                self.assertEqual(Image.MAX_IMAGE_PIXELS, old)
                if fault:
                    self.assertFalse(output.getvalue())
                else:
                    obj = json.loads(output.getvalue())
                    self.assertEqual((obj["status"], obj["mode"], obj["counters"]["chunk_files"]),
                                     ("ok", method, 2))


if __name__ == "__main__":
    unittest.main()
