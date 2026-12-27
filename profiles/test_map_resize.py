"""Generated PNG checks for Desk's full-image and partial map routes."""
import tempfile
import unittest
from contextlib import closing
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import pair_data
import zarr
from demo import make_demo
from numcodecs import blosc
from pair_data import Pair, PairError
from PIL import Image


class MapResize(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(blosc.set_nthreads, blosc.get_nthreads())
        blosc.set_nthreads(1)
        cls.enterClassContext(zarr.config.set({"async.concurrency": 1, "threading.max_workers": 1}))
        tmp = cls.enterClassContext(tempfile.TemporaryDirectory())
        cls.root = make_demo(Path(tmp) / "demo")

    def setUp(self):
        self.pair = self.enterContext(closing(Pair(self.root)))

    def check_view(self, x, y, w, h, ow, oh):
        # Reference: crop in integer coordinates before any BOX resampling.
        with Image.open(self.root / "image.png") as original, BytesIO() as encoded:
            with original.crop((x, y, x+w, y+h)) as crop:
                if (w, h) == (ow, oh):
                    crop.save(encoded, format="PNG")
                else:
                    with crop.resize((ow, oh), Image.Resampling.BOX) as tile:
                        tile.save(encoded, format="PNG")
            self.assertEqual(self.pair.map_png(x, y, w, h, ow, oh), encoded.getvalue())

    def test_reduced_full_frame_borrows_the_open_image(self):
        p = self.pair
        before = p.inspect(768, 512)
        with patch.object(p._image, "crop", side_effect=AssertionError("full copy")):
            for size in ((800, 534), (1, 1), (p.w, 79), (37, p.h), (800, 534)):
                with self.subTest(size=size):
                    self.check_view(0, 0, p.w, p.h, *size)
        self.assertEqual(before, p.inspect(768, 512))

    def test_offset_views_keep_the_integer_crop(self):
        p = self.pair
        for args in ((0, 0, p.w, p.h, p.w, p.h), (0, 0, p.w-1, p.h, 317, 251),
                     (1, 1, p.w-1, p.h-1, 317, 251), (1494, 868, 43, 157, 36, 53),
                     (211, 93, 733, 413, 127, 89), (255, 255, 3, 5, 3, 5)):
            with self.subTest(args=args):
                self.check_view(*args)

    @unittest.skipUnless(pair_data.PILLOW_VERSION == "13.0.0", "requires pinned BOX order")
    def test_bands_match_crop_first_and_stay_within_budget(self):
        image = self.pair._image
        with (patch.object(pair_data, "LARGE_CROP", 1),
              patch.object(pair_data, "BAND_PIXELS", 3074),
              patch.object(image, "crop", wraps=image.crop) as cuts):
            for args in ((1, 5, 1535, 1017, 389, 176), (1494, 868, 43, 157, 36, 53),
                         (9, 27, 83, 103, 83, 31), (37, 21, 207, 51, 71, 51),
                         *((11, 25, 113, h, 67, 46) for h in (137, 138, 139))):
                with self.subTest(args=args):
                    cuts.reset_mock()
                    self.check_view(*args)
                    boxes = [call.args[0] for call in cuts.call_args_list]
                    areas = [(r-x)*(b-y) for x, y, r, b in boxes]
                    self.assertGreater(len(areas), 1)
                    self.assertLessEqual(max(areas), pair_data.BAND_PIXELS)
                    self.assertEqual(sum(areas), args[2] * args[3])

    def test_other_pillow_versions_retain_regular_crop(self):
        with (patch.object(pair_data, "PILLOW_VERSION", "unknown"),
              patch.object(pair_data, "LARGE_CROP", 1),
              patch.object(pair_data, "_reduce_crop", side_effect=AssertionError("unexpected"))):
            self.check_view(7, 9, 1357, 962, 391, 237)

    @unittest.skipUnless(pair_data.PILLOW_VERSION == "13.0.0", "requires pinned BOX order")
    def test_band_failure_allows_a_new_request(self):
        before = self.pair.inspect(255, 255)
        limit = Image.MAX_IMAGE_PIXELS
        with (patch.object(pair_data, "LARGE_CROP", 1),
              patch.object(Image.Image, "paste", side_effect=OSError("interrupted")),
              self.assertRaises(PairError)):
            self.pair.map_png(1, 1, 1535, 1023, 103, 97)
        self.assertEqual(Image.MAX_IMAGE_PIXELS, limit)
        self.assertEqual(before, self.pair.inspect(255, 255))
        self.check_view(1, 1, 1535, 1023, 103, 97)

    def test_resize_failure_does_not_close_or_mutate_the_map(self):
        p = self.pair
        limit = Image.MAX_IMAGE_PIXELS
        before = p.inspect(768, 512)
        with (patch.object(p._image, "resize", side_effect=OSError("generated failure")),
              self.assertRaises(PairError)):
            p.map_png(0, 0, p.w, p.h, 73, 53)
        self.assertEqual(Image.MAX_IMAGE_PIXELS, limit)
        self.assertEqual(before, p.inspect(768, 512))
        self.check_view(0, 0, p.w, p.h, 73, 53)
        with self.assertRaises(PairError):
            p.map_png(0, 0, p.w, p.h, p.w+1, 53)
        p.close()
        with self.assertRaises(PairError):
            p.map_png(0, 0, p.w, p.h, 73, 53)


if __name__ == "__main__":
    unittest.main()
