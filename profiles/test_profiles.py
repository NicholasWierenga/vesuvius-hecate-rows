"""Generated-only tests. No model, network, real bundle or upstream code."""
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from numcodecs import Blosc, blosc
from PIL import Image
import zarr
from zarr.storage import LocalStore

import profiles


def make_demo(path, depth=16, reverse=True, extra=3):
    """Write a new, synthetic sparse bundle and return the known arrays."""
    path = Path(path)
    path.mkdir()
    nz, h, w = depth + extra, 259, 261
    order = list(range(nz))
    if reverse:
        order.reverse()
    selected = order[extra // 2:extra // 2 + depth]
    planes = sorted(selected[1:-1] if depth == 64 else selected)
    pitch = {16: 9.6, 64: 2.4}[depth]
    side = dict(checkpoint=f"hecate_{pitch}um.pth", shape_yx=[h, w], sampling_um=pitch,
                stride=depth * 2, central_depth=depth, precision="bf16", reverse_z=reverse,
                probabilities="uint8 = round(255 * probability); no min-max scaling")
    (path / "image.json").write_text(json.dumps(side), encoding="utf-8")
    png = np.zeros((h, w), np.uint8)
    data = np.zeros((nz, h, w), np.uint8)
    for i, (x, y) in enumerate([(0, 0), (259, 3), (2, 255), (255, 256), (260, 258)], 1):
        png[y, x] = 255 - i
        data[planes, y, x] = (np.array(planes) * 3 + 7*i) % 256
    # At least one genuinely absent Zarr chunk in an evaluated plane.
    data[planes[2]] = 0
    Image.fromarray(png).save(path / "image.png")
    arr = zarr.open_array(path / "volume.zarr", mode="w-", shape=data.shape, chunks=(1,256,256),
                          zarr_format=2, dtype="u1", fill_value=0,
                          compressor=Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE))
    arr.attrs.update(dict(side, axes=["z", "y", "x"], spacing_um=[pitch]*3,
                          evaluated_z_interval=[planes[0],planes[-1]+1], z_order="same as input",
                          outside_evaluated_z="zero; not evaluated",
                          background="empty CT columns zeroed; no intensity threshold"))
    arr[:] = data
    return png, data, planes


class Reader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        blosc.set_nthreads(1)
        cls.enterClassContext(zarr.config.set({"async.concurrency": 1, "threading.max_workers": 1}))
        cls.tmp = Path(cls.enterClassContext(tempfile.TemporaryDirectory()))
        cls.path = cls.tmp / "demo"
        cls.png, cls.data, cls.z = make_demo(cls.path)

    def test_native_order_and_offsets(self):
        for depth, reverse, extra in [(16,True,5), (16,False,15), (64,False,45), (64,True,3),
                                      (16,False,0), (64,True,2)]:
            with self.subTest(depth=depth, reverse=reverse, extra=extra):
                out = self.tmp / f"sample-{depth}-{extra}"
                png, data, planes = make_demo(out, depth, reverse, extra)
                xy = [(259,3), (255,256), (260,258), (0,0), (2,255), (259,3)]
                origin = len(data)//2
                reply = profiles.profiles(out, [dict(x=x, y=y) for x,y in xy], origin)
                self.assertEqual(reply["shape_zyx"], list(data.shape))
                self.assertEqual(reply["z_native"], planes)
                self.assertEqual(reply["offset_planes"], [z-origin for z in planes])
                self.assertEqual(reply["probability_divisor"], 255)
                for row,(x,y) in zip(reply["points"], xy, strict=True):
                    self.assertEqual((row["x"],row["y"]), (x,y))
                    self.assertEqual(row["head2d_u8"], png[y,x])
                    self.assertEqual(row["head3d_u8"], data[planes,y,x].tolist())

    def test_grouped_reads_include_fill(self):
        seen = Counter()
        original = LocalStore.get
        async def audit(store, key, *args, **kwargs):
            if key[0].isdigit():
                seen[key] += 1
            return await original(store, key, *args, **kwargs)
        pts = [dict(x=0, y=0),dict(x=4, y=7),dict(x=259, y=3),dict(x=0, y=0)]
        self.assertFalse((self.path / "volume.zarr" / f"{self.z[2]}.0.0").exists())
        with patch.object(LocalStore, "get", audit):
            result = profiles.profiles(self.path, pts)
        expected = Counter(f"{z}.0.{tile}" for z in self.z for tile in (0,1))
        self.assertEqual(seen, expected)
        self.assertEqual(result["points"][0]["head3d_u8"][2], 0)
        self.assertEqual(result["points"][0], result["points"][-1])
        self.assertIsNone(result["offset_planes"])

    def test_support_is_separate_from_quantized_zero(self):
        pts = [dict(x=1,y=1),dict(x=2,y=1,supported=False),dict(x=3,y=1,supported=True)]
        result = profiles.profiles(self.path, pts)
        a,b,c = result["points"]
        self.assertEqual([a["column_support"],b["column_support"],c["column_support"]],
                         ["unknown", "unsupported", "supported"])
        self.assertEqual(a["head3d_u8"], [0]*16)
        self.assertEqual(c["head3d_u8"], [0]*16)
        self.assertEqual(b["head2d_u8"], 0)
        self.assertIsNone(b["head3d_u8"])
        with self.assertRaises(ValueError):
            profiles.profiles(self.path, [dict(x=0, y=0, supported=False)])

    def test_single_point_and_repeated_support(self):
        single = profiles.profiles(self.path, [dict(x=259,y=3)])
        self.assertEqual(single["points"][0]["head3d_u8"], self.data[self.z,3,259].tolist())
        records = [dict(x=1,y=1),dict(x=1,y=1,supported=False)]
        response = profiles.profiles(self.path, records)
        self.assertEqual([r["column_support"] for r in response["points"]], ["unsupported"]*2)

    def test_invalid_requests(self):
        for points in [[], [dict(x=-1, y=0)], [dict(x=0,y=259)], [dict(x=261,y=0)],
                       [dict(x=0.0,y=0)], [dict(x=True,y=0)], [dict(x=0,y=0,supported=1)],
                       [dict(x=1,y=1,supported=True),dict(x=1,y=1,supported=False)],
                       [dict(x=0,y=0,z=1)], [dict(x=1)]]:
            with self.assertRaises(ValueError):
                profiles.profiles(self.path, points)
        for plane in (-1, len(self.data), True, 1.5):
            with self.assertRaises(ValueError):
                profiles.profiles(self.path, [dict(x=1, y=5)], plane)

    def test_bad_metadata_or_image(self):
        for rel, field, changed in [
            ("image.json","precision","fp32"), ("image.json","reverse_z", False),
            ("volume.zarr/.zattrs","z_order","reversed"),
            ("volume.zarr/.zattrs","evaluated_z_interval",[1,17]),
            ("volume.zarr/.zattrs","axes",["z","x","y"]),
            ("volume.zarr/.zattrs","spacing_um",[9.6,9.6,2.4]),
            ("volume.zarr/.zarray","fill_value",1), ("volume.zarr/.zarray","dtype","<f4")]:
            path = self.path / rel
            src = path.read_bytes()
            try:
                path.write_text(json.dumps({**json.loads(src),field:changed}),encoding="utf-8")
                with self.assertRaises(ValueError):
                    profiles.profiles(self.path, [dict(x=0,y=0)])
            finally:
                path.write_bytes(src)
        path = self.path / "image.png"
        src = path.read_bytes()
        try:
            Image.fromarray(self.png.T).save(path)
            with self.assertRaises(ValueError):
                profiles.profiles(self.path, [dict(x=0,y=0)])
            Image.fromarray(self.png).convert("1").save(path)
            with self.assertRaisesRegex(ValueError, "8-bit"):
                profiles.profiles(self.path, [dict(x=0,y=0)])
        finally:
            path.write_bytes(src)

    def test_cli(self):
        path = self.tmp / "demo-points.json"
        text = '[{"x":259,"y":3},{"x":0,"y":0}]'
        path.write_text(text, encoding="utf-8")
        out = []
        for args in [["--xy","259","3","--xy","0","0"],["--points","-"],["--points",str(path)]]:
            stream = io.StringIO()
            with patch("sys.stdin",io.StringIO(text)), redirect_stdout(stream):
                profiles.main([str(self.path), "--reference-z", "9", *args])
            out.append(json.loads(stream.getvalue()))
        self.assertEqual(out[0],out[1])
        self.assertEqual(out[0],out[2])
        self.assertEqual(out[0]["points"][0]["head2d_u8"], int(self.png[3,259]))

    def test_cli_no_implicit_points_or_partial_json(self):
        for args in ([], ["--xy","0","0","--xy","-1","2"], ["--points","-"]):
            stream = io.StringIO()
            with patch("sys.stdin", io.StringIO('[{"x":1,"x":2,"y":3}]')), redirect_stdout(stream), \
                 redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as failure:
                profiles.main([str(self.path), *args])
            self.assertEqual(failure.exception.code, 2)
            self.assertEqual(stream.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
