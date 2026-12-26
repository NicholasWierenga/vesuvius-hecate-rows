"""Small generated checks for explicit, bounded PNG reads."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image, PngImagePlugin
import profiles


class PixelLimitTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.image = self.root / "image.png"
        with Image.new("L", (5, 3), 18) as im:
            im.putpixel((4, 1), 72)
            im.save(self.image)
        arr = self.root / "volume.zarr"
        arr.mkdir()
        side = dict(checkpoint="hecate_9.6um.pth", shape_yx=[3,5], sampling_um=9.6,
                    stride=32, central_depth=16, precision="bf16", reverse_z=True,
                    probabilities="uint8 = round(255 * probability); no min-max scaling")
        attrs = dict(side, axes=["z","y","x"], spacing_um=[9.6]*3, evaluated_z_interval=[3,19],
                     z_order="same as input", outside_evaluated_z="zero; not evaluated",
                     background="empty CT columns zeroed; no intensity threshold")
        spec = dict(zarr_format=2, shape=[21,3,5], chunks=[1,256,256], order="C", dtype="|u1",
                    fill_value=0, dimension_separator=".", filters=None,
                    compressor=dict(id="blosc",cname="zstd",clevel=3,shuffle=2,blocksize=0))
        for file, data in [(self.root/"image.json",side), (arr/".zarray",spec), (arr/".zattrs",attrs)]:
            file.write_text(json.dumps(data), encoding="utf8")
        self.points = [dict(x=4,y=1), dict(x=0,y=0), dict(x=4,y=1)]

    def test_ordinary_and_opted_in_match(self):
        expected = profiles.profiles(self.root, self.points, 6)
        self.assertEqual(expected["points"][0]["head2d_u8"], 72)
        self.assertEqual(expected["points"][0]["column_support"], "unknown")
        self.assertEqual(expected["points"][0]["head3d_u8"], [0]*16)
        for cap in (15,16,402653184):
            self.assertEqual(profiles.profiles(self.root,self.points,6,max_pixels=cap),expected)

    def test_cli_suggests_exact_limit_and_accepts_json(self):
        stderr, stdout = io.StringIO(), io.StringIO()
        with patch.object(Image, "MAX_IMAGE_PIXELS", 7):
            with redirect_stderr(stderr), redirect_stdout(stdout), self.assertRaises(SystemExit) as fail:
                profiles.main([str(self.root), "--xy", "4","1"])
            self.assertEqual(fail.exception.code, 2)
            self.assertIn("--max-pixels 15", stderr.getvalue())
            self.assertEqual(stdout.getvalue(), "")
            with patch("sys.stdin", io.StringIO(json.dumps(self.points))), redirect_stdout(stdout):
                profiles.main([str(self.root), "--points","-", "--max-pixels","15","--reference-z","6"])
            saved = json.loads(stdout.getvalue())
            self.assertEqual(saved["offset_planes"], list(range(-3,13)))
            self.assertEqual(saved["points"][0]["head2d_u8"], 72)
            self.assertEqual(Image.MAX_IMAGE_PIXELS,7)

    def test_does_not_raise_process_wide_limit_even_during_decode(self):
        orig = PngImagePlugin.PngImageFile.load
        observed = []
        def track(image,*args,**kwargs):
            observed.append(Image.MAX_IMAGE_PIXELS)
            return orig(image,*args,**kwargs)
        with patch.object(Image,"MAX_IMAGE_PIXELS",7):
            with patch.object(PngImagePlugin.PngImageFile,"load",track):
                profiles.profiles(self.root, self.points, max_pixels=15)
            self.assertTrue(observed)
            self.assertEqual(set(observed), {7})
            with patch.object(PngImagePlugin.PngImageFile,"load",side_effect=OSError("fixture")):
                with self.assertRaises(OSError):
                    profiles.profiles(self.root, self.points, max_pixels=15)
            self.assertEqual(Image.MAX_IMAGE_PIXELS,7)
            with self.assertRaisesRegex(profiles.QueryError, "--max-pixels 15"):
                profiles.profiles(self.root, self.points)

    def test_bad_caps_and_oversized_axes_fail_before_decoder(self):
        with patch.object(PngImagePlugin.PngImageFile, "load") as load:
            for cap in (0, -1, 14, True, 15.0, "15", 402653185, 2**80):
                with self.subTest(cap=cap), self.assertRaises(profiles.QueryError):
                    profiles.profiles(self.root, self.points, max_pixels=cap)
            for w,h in [(131073,1),(1,131073),(20000,20200)]:
                with self.assertRaises(profiles.QueryError):
                    profiles._read_head(self.image,w,h,[(0,0)],402653184)
            load.assert_not_called()

    def test_mismatched_and_malformed_headers_fail_before_decoder(self):
        good = self.image.read_bytes()
        with Image.new("L",(3,5)) as swapped:
            swapped.save(self.image)
        with patch.object(PngImagePlugin.PngImageFile,"load") as load:
            for image in [self.image.read_bytes(), good[:26], good[:32]+bytes([good[32]^1])+good[33:]]:
                self.image.write_bytes(image)
                for cap in (None,15):
                    with self.assertRaises(profiles.QueryError):
                        profiles.profiles(self.root, self.points, max_pixels=cap)
            load.assert_not_called()

    def test_corrupt_body_and_transparency(self):
        bad = bytearray(self.image.read_bytes())
        bad[bad.index(b"IDAT")+4] ^= 1
        self.image.write_bytes(bad)
        with patch.object(Image,"MAX_IMAGE_PIXELS",7):
            with self.assertRaises((profiles.QueryError,OSError)):
                profiles.profiles(self.root,self.points,max_pixels=15)
            self.assertEqual(Image.MAX_IMAGE_PIXELS,7)
        with Image.new("L",(5,3)) as im:
            im.save(self.image,transparency=0)
        with self.assertRaises(profiles.QueryError):
            profiles.profiles(self.root,self.points,max_pixels=15)


if __name__=="__main__":
    unittest.main()
