"""Generated-only tests for explicit local region sets and address isolation."""
from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
from copy import deepcopy
import http.client
import json
from pathlib import Path
import shutil
import tempfile
import threading
import unittest
from urllib.parse import urlsplit

from numcodecs import blosc
from PIL import Image

from depth_desk import server_for
from regions import LaunchError, Regions, PairError
from test_profiles import make_demo


class RegionTests(unittest.TestCase):
    def setUp(self):
        blosc.set_nthreads(1)
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        make_demo(self.root / "region-0001")
        shutil.copytree(self.root / "region-0001", self.root / "region-0002")
        # Equal shapes and different map bytes expose stale active-region state.
        with Image.new("L", (261, 259), 17) as head:
            head.save(self.root / "region-0002/image.png")
        self.index = dict(format="hecate-rows-roi-v1", parent_shape_zyx=[19, 700, 700],
                          regions=[dict(bundle="region-0001", box_xyxy=[11, 20, 272, 279]),
                                   dict(bundle="region-0002", box_xyxy=[12, 20, 273, 279])])
        self.file = self.root / "index.json"
        self.file.write_text(json.dumps(self.index), encoding="utf-8")

    def test_inconsistent_metadata(self):
        for field, value in [("bundle", "region-0001"), ("bundle", "../region-0002"),
                             ("box_xyxy", [False, 0, 261, 259]),
                             ("box_xyxy", [12, 20, 272, 279]),
                             ("box_xyxy", [441, 20, 702, 279])]:
            obj = deepcopy(self.index)
            obj["regions"][1][field] = value
            self.file.write_text(json.dumps(obj), encoding="utf-8")
            with self.subTest(field=field, value=value), self.assertRaises(PairError):
                Regions(self.root)

    def test_mixed_demo_markers(self):
        # Matching flags on both sidecars are still ambiguous across a set.
        for row in self.index["regions"]:
            for name in ("image.json", "volume.zarr/.zattrs"):
                path = self.root / row["bundle"] / name
                record = {**json.loads(path.read_bytes()), "synthetic_demo": True}
                path.write_text(json.dumps(record), encoding="utf-8")
            if row == self.index["regions"][0]:
                with self.assertRaisesRegex(PairError, "cannot be mixed"):
                    Regions(self.root)
        with closing(Regions(self.root)) as regions:
            self.assertTrue(regions.manifest()["generated"])

    def test_generated_region_markers(self):
        tags = dict(synthetic_demo=True, checkpoint_loaded=False, generator="roi/example.py")
        marked = {**self.index, **tags}
        self.file.write_text(json.dumps(marked), encoding="utf-8")
        with self.assertRaises(PairError):
            Regions(self.root)
        for row in self.index["regions"]:
            for name in ("image.json", "volume.zarr/.zattrs"):
                path = self.root / row["bundle"] / name
                record = {**json.loads(path.read_bytes()), **tags}
                path.write_text(json.dumps(record), encoding="utf-8")
        with closing(Regions(self.root)) as regions:
            info = regions.manifest()
            self.assertTrue(info["generated"])
            self.assertFalse(tags.keys() & info.keys())
            self.assertTrue(regions.pair(1).generated)
        for change in ({"synthetic_demo": 1}, {"checkpoint_loaded": 0},
                       {"generator": "unknown"}, {"extra": "unknown"}):
            self.file.write_text(json.dumps({**marked, **change}), encoding="utf-8")
            with self.subTest(change=change), self.assertRaises(PairError):
                Regions(self.root)
        self.file.write_text(json.dumps(marked), encoding="utf-8")
        record["checkpoint_loaded"] = True
        path.write_text(json.dumps(record), encoding="utf-8")
        with self.assertRaises(PairError):
            Regions(self.root)

    def test_optional_launch(self):
        boxes = [r["box_xyxy"] for r in self.index["regions"]]
        record = dict(format="hecate-rows-launch-v1", shape_zyx=[19, 700, 700],
                      boxes_sha256=sha256(json.dumps(boxes, separators=(",", ":")).encode()).hexdigest(),
                      spacing_um=9.6, reverse_z=True, stride=32, precision="bf16",
                      pins_sha256={"hecate_9.6um.pth": "0" * 64}, requested_array="private")
        path = self.root / "launch.json"
        raw = json.dumps(record).encode()
        with closing(Regions(self.root)) as regions:
            public = regions.manifest()
            path.write_bytes(raw)
            with self.assertRaises(PairError):
                regions.pair(0)
        with closing(Regions(self.root)) as regions:
            self.assertEqual(regions.manifest(), public)
            self.assertEqual(regions.pair(1).inspect(0, 0)["head2d_u8"], 17)
            path.write_bytes(raw.replace(b"private", b"changed"))
            with self.assertRaises(PairError):
                regions.pair(1)
        for key, value in (("format", "other"), ("boxes_sha256", "a" * 64),
                           ("shape_zyx", [19, 701, 700]), ("shape_zyx", [19, 700.0, 700]),
                           ("spacing_um", 9.61), ("reverse_z", 1), ("stride", 32.0),
                           ("precision", "fp32"), ("pins_sha256", {"hecate_2.4um.pth": "0" * 64})):
            path.write_bytes(json.dumps({**record, key: value}).encode())
            with self.subTest(key=key, value=value), self.assertRaises(LaunchError):
                Regions(self.root)
        path.write_bytes(raw)
        for replacement in ([boxes[0], [13, 20, 274, 279]], boxes[::-1], boxes[:1]):
            altered = deepcopy(self.index)
            altered["regions"] = altered["regions"][:len(replacement)]
            for item, box in zip(altered["regions"], replacement, strict=True):
                item["box_xyxy"] = box
            self.file.write_bytes(json.dumps(altered).encode())
            with self.subTest(boxes=replacement), self.assertRaisesRegex(LaunchError, "ordered boxes"):
                Regions(self.root)

    def test_change_after_open(self):
        with closing(Regions(self.root)) as regions:
            first = regions.pair(0)
            self.assertEqual(first.inspect(0, 0)["head2d_u8"], 254)
            second = regions.pair(1)
            with self.assertRaises(PairError):
                first.inspect(0, 0)
            self.assertEqual(second.inspect(1, 0)["head2d_u8"], 17)
            self.index["regions"].reverse()
            self.file.write_text(json.dumps(self.index), encoding="utf-8")
            with self.assertRaises(PairError):
                regions.pair(1)

    def test_fixed_request_scope(self):
        with closing(Regions(self.root)) as regions:
            server, url = server_for(regions=regions, generated=True)
            link = urlsplit(url)
            self.assertEqual(link.hostname, "127.0.0.1")
            stem = link.path.removesuffix("region-0001/")

            def get(path, code, **headers):
                with closing(http.client.HTTPConnection(link.hostname, link.port, timeout=5)) as conn:
                    conn.request("GET", path, headers=headers)
                    response = conn.getresponse()
                    self.assertEqual(response.status, code)
                    self.assertIn("no-store", response.getheader("Cache-Control"))
                    return response.getheader("X-Depth-Region"), response.read()

            with server:
                worker = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .03})
                worker.start()
                try:
                    for path in ("info", "region-0000/info", "region-0003/info", "region-1/info",
                                 "region-0002/../info", "region-0002/image.png",
                                 "region-0002/%2e%2e/index.json", "region-0002/info?file=x"):
                        get(stem + path, 404)
                    get(link.path + "regions", 403, Host="wrong.invalid")
                    get(link.path + "info", 403, Origin="http://wrong.invalid")
                    get(link.path + "point?x=261&y=0", 422)
                    get(link.path + "point?x=0&x=1&y=0", 422)
                    # The same parent point (12,20) is local (1,0) then (0,0).
                    for i, x, value in [(1, 1, 0), (2, 0, 17), (1, 1, 0)]:
                        name = f"region-{i:04d}"
                        path = stem + name + "/"
                        scoped, raw = get(path + "regions", 200)
                        self.assertEqual(scoped, name)
                        self.assertEqual(json.loads(raw)["active"], i - 1)
                        scoped, data = get(path + f"point?x={x}&y=0", 200)
                        self.assertEqual(scoped, name)
                        self.assertEqual(json.loads(data)["head2d_u8"], value)

                    def check_selection(i):
                        name = f"region-{i:04d}"
                        path = stem + name + "/"
                        expected = 254 if i == 1 else 17
                        tag, point = get(path + "point?x=0&y=0", 200)
                        self.assertEqual((tag, json.loads(point)["head2d_u8"]), (name, expected))
                        tag, png = get(path + "map?x=0&y=0&w=1&h=1&ow=1&oh=1", 200)
                        with Image.open(BytesIO(png)) as tile:
                            self.assertEqual((tag, tile.getpixel((0, 0))), (name, expected))

                    with ThreadPoolExecutor(max_workers=2) as pool:
                        list(pool.map(check_selection, (1, 2, 1, 2)))
                    self.file.write_text("{}", encoding="utf-8")
                    for path in ("regions", "info", "map?x=0&y=0&w=1&h=1&ow=1&oh=1", "point?x=0&y=0"):
                        _, raw = get(link.path + path, 422)
                        self.assertNotIn(str(self.root).encode(), raw)
                finally:
                    server.shutdown()
                    worker.join(3)
                    self.assertFalse(worker.is_alive())


if __name__ == "__main__":
    unittest.main()
