"""Generated checks only. No checkpoint, native data or browser is required."""
from contextlib import closing
import http.client
from io import BytesIO
import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.parse import urlsplit

from numcodecs import blosc
from PIL import Image
import zarr

from demo import make_demo
from depth_desk import server_for
from pair_data import Pair, PairError
from profiles import profiles


class DeskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        blosc.set_nthreads(1)
        cls.config = zarr.config.set({"async.concurrency": 1, "threading.max_workers": 1})
        cls.config.__enter__()
        cls.addClassCleanup(cls.config.__exit__, None, None, None)
        cls.disk = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.disk.cleanup)
        cls.root = make_demo(Path(cls.disk.name) / "test")
        cls.expected = [2,5,17,56,143,239,187,93,41,22,29,74,132,84,29,6]

    def test_coordinates(self):
        with closing(Pair(self.root)) as p:
            self.assertEqual(p.stats()["misses"], 0)
            self.assertEqual(p.info()["z_native"], list(range(3,19)))
            self.assertTrue(p.reverse)
            r = p.inspect(768,512)
            self.assertEqual(r["column_support"], "unknown")
            self.assertEqual(r["head2d_u8"], 225)
            self.assertEqual(r["head3d_u8"], self.expected)
            self.assertEqual(r["head3d_storage"], ["stored"] * 16)
            self.assertEqual([row[64] for row in r["xz"]["rows"]], self.expected)
            self.assertEqual([row[64] for row in r["yz"]["rows"]], self.expected)
            self.assertEqual([row[65] for row in r["xz"]["rows"]], [v+2 for v in self.expected])
            self.assertEqual([row[65] for row in r["yz"]["rows"]], [v+4 for v in self.expected])
            before = p.stats()
            self.assertEqual(before["misses"], 48)
            self.assertEqual(r, p.inspect(768,512))
            self.assertEqual(p.stats()["misses"],before["misses"])

    def test_sparse_seams(self):
        with closing(Pair(self.root)) as p:
            coords=[(0,0),(255,255),(256,255),(255,256),(256,256),(1536,1024)]
            expected=profiles(self.root,[dict(x=x,y=y) for x,y in coords])
            for (x,y),ref in zip(coords,expected["points"],strict=True):
                got=p.inspect(x,y)
                self.assertEqual(got["head2d_u8"],ref["head2d_u8"])
                self.assertEqual(got["head3d_u8"],ref["head3d_u8"])
            self.assertEqual(got["head3d_u8"],[0]*16)
            self.assertEqual(got["head3d_storage"], ["fill"] * 16)
            self.assertEqual(got["column_support"],"unknown")
            self.assertEqual(len(got["xz"]["rows"][0]),65)
            self.assertGreater(p.stats()["fill"],0)
            self.assertLessEqual(p.stats()["peak_cache_bytes"],16*1024**2)

    def _empty_pair(self, root):
        (root / "volume.zarr").mkdir()
        for name in ("image.png", "image.json", "volume.zarr/.zarray", "volume.zarr/.zattrs"):
            (root / name).write_bytes((self.root / name).read_bytes())

    def test_storage_at_seam(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._empty_pair(root)
            volume = zarr.open_array(root / "volume.zarr", mode="r+", zarr_format=2)
            volume[3, 255, 255] = 91
            volume[7, 255, 257] = 48  # Same tile as X=256, whose stored byte is zero.
            volume[18, 255, 256] = 201
            with closing(Pair(root)) as p:
                for x, stored in ((256, {7: 0, 18: 201}), (255, {3: 91}), (257, {7: 48, 18: 0})):
                    with self.subTest(x=x):
                        point = p.inspect(x, 255)
                        self.assertEqual(point["column_support"], "unknown")
                        self.assertEqual(point["head3d_u8"], [stored.get(z, 0) for z in range(3, 19)])
                        self.assertEqual(point["head3d_storage"], [
                            "stored" if z in stored else "fill" for z in range(3, 19)
                        ])
                        misses = p.stats()["misses"]
                        self.assertEqual(p.inspect(x, 255), point)
                        self.assertEqual(p.stats()["misses"], misses)

    def test_map_and_bounds(self):
        with closing(Pair(self.root)) as p:
            with Image.open(BytesIO(p.map_png(255,255,2,2,2,2))) as tile:
                self.assertEqual(tile.tobytes(),bytes([111,112,113,114]))
            self.assertEqual(p.stats()["misses"],0)
            for args in [(-1,0),(1,1025),(0,True),(1.2,3),(1537,0)]:
                with self.assertRaises(PairError):
                    p.inspect(*args)
            with self.assertRaises(PairError):
                p.map_png(0,0,100,100,101,100)

    def test_reject_bad_sidecar(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            self._empty_pair(p)
            meta = json.loads((self.root/"image.json").read_bytes())
            meta["reverse_z"]=False
            (p/"image.json").write_text(json.dumps(meta))
            with self.assertRaises(PairError):
                Pair(p)

    def test_demo_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._empty_pair(root)
            side = root / "image.json"
            attrs = root / "volume.zarr/.zattrs"
            a, b = (json.loads(file.read_bytes()) for file in (side, attrs))
            for value in (False, None, 1, "true"):
                side.write_text(json.dumps(dict(a, synthetic_demo=value)))
                with self.assertRaises(PairError):
                    Pair(root)
            del a["synthetic_demo"]
            side.write_text(json.dumps(a))
            with self.assertRaises(PairError):
                Pair(root)
            del b["synthetic_demo"]
            attrs.write_text(json.dumps(b))
            with closing(Pair(root)) as p:
                self.assertFalse(p.generated)

    def test_local_only(self):
        with closing(Pair(self.root)) as p:
            server,url=server_for(p)  # Ordinary directory argument, no demo override
            link=urlsplit(url)
            self.assertEqual(link.hostname,"127.0.0.1")
            def request(path,status,**kw):
                with closing(http.client.HTTPConnection(link.hostname,link.port,timeout=5)) as c:
                    c.request("GET",path,**kw)
                    response=c.getresponse()
                    self.assertEqual(response.status,status)
                    self.assertIn("no-store",response.getheader("Cache-Control"))
                    return response.read()
            worker=threading.Thread(target=server.serve_forever,kwargs={"poll_interval":.1})
            try:
                worker.start()
                request("/info",404)
                self.assertIs(json.loads(request(link.path+"info",200))["generated"], True)
                request(link.path+"image.json",404)
                request(link.path+"info",403,headers={"Host":"wrong.invalid"})
                request(link.path+"point?x=1&x=2&y=3",422)
                result=request(link.path+"point?x=768&y=512",200)
                point = json.loads(result)
                self.assertEqual(point["head3d_u8"], self.expected)
                self.assertEqual(point["head3d_storage"], ["stored"] * 16)
            finally:
                server.shutdown()
                worker.join()
                server.server_close()


if __name__=="__main__":
    unittest.main()
