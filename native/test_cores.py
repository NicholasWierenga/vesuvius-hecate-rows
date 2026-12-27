# SPDX-License-Identifier: MIT
"""Generated checks only. No provider, checkpoint, GPU, scan or network required."""

import contextlib
import hashlib
import io
import json
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
from numcodecs import Blosc

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cores

# Integer geometry is real. All values, inputs, records and job results below are synthetic.
H, W = 14682, 21231
POINTS = [(0, 0, 255), (7168, 31, 100), (14426, 20975, 61)]
ZERO = (14681, 21230, 47)


def write_json(path, doc):
    path.write_text(json.dumps(doc), encoding="ascii")


def artificial_source(root):
    root.mkdir()
    write_json(root / ".zarray", dict(zarr_format=2, shape=[109, H, W], chunks=[109, 128, 128],
                                      dtype="|u1", compressor=None, fill_value=0, order="C",
                                      filters=None, dimension_separator="/"))
    for z, (y, x, v) in zip([22, 23, 85, 38], [*POINTS, (6912, 21119, 9)], strict=True):
        path = root / "0" / str(y//128) / str(x//128)
        path.parent.mkdir(parents=True, exist_ok=True)
        block = bytearray(109*128*128)
        block[(z*128+y%128)*128+x%128] = v
        path.write_bytes(block)


def sample_digest(root):
    # Independent test-only witness for our four artificial input chunks.
    keys = [".zarray", "0/0/0", "0/54/164", "0/56/0", "0/112/163"]
    assert sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()) == sorted(keys)
    return hashlib.sha256(b"".join(
        key.encode() + b"\n" + hashlib.sha256((root/key).read_bytes()).hexdigest().encode() + b"\n"
        for key in keys)).hexdigest()


def png(path, h, points):
    def block(tag, raw):
        return struct.pack(">I", len(raw)) + tag + raw + struct.pack(">I", zlib.crc32(tag+raw))

    special = {}
    for y, x, value in points:
        row = special.setdefault(y, bytearray(W+1))
        row[0] = 1
        row[x+1] = value
        if x+1 < W:
            row[x+2] = (-value) % 256
    blank = b"\x01" + bytes(W)
    enc = zlib.compressobj(1)
    body = b"".join(enc.compress(special.get(i, blank)) for i in range(h)) + enc.flush()
    with path.open("wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(block(b"IHDR", struct.pack(">II5B", W, h, 8, 0, 0, 0, 0)))
        for i in range(0, len(body), 65536):
            f.write(block(b"IDAT", body[i:i+65536]))
        f.write(block(b"IEND", b""))


def bundle(root, band=None, *, flat=POINTS, deep=POINTS, extra=False):
    start, end = (band.start, band.stop) if band else (0, H)
    height = end - start
    out = root / "bundle"
    vol = out / "volume.zarr"
    vol.mkdir(parents=True)
    side, header, attrs = cores.expected_meta(height, W)
    write_json(out / "image.json", side)
    write_json(vol / ".zarray", header)
    write_json(vol / ".zattrs", attrs)
    png(out / "image.png", height, [(y-start, x, v) for y, x, v in flat if start <= y < end])
    codec = Blosc(cname="zstd", clevel=3, shuffle=2)
    tiles = {}
    for y, x, value in deep:
        if start <= y < end:
            key = f"84.{(y-start)//256}.{x//256}"
            tiles.setdefault(key, np.zeros((256, 256), dtype="u1"))[(y-start)%256, x%256] = value
    if extra:
        tiles["23.0.0"] = np.zeros((256, 256), dtype="u1")
    for key, arr in tiles.items():
        (vol / key).write_bytes(codec.encode(arr))
    counts = dict(input_get_unique=((height+127)//128)*166)
    stats = dict(mode="M" if band else "S", device="synthetic", torch="test", numpy="test",
                 zarr="test", cuda="test", precision="bf16", batch=2, worker_s=1,
                 peak_alloc=1, peak_reserved=1, instrumentation=counts)
    if band:
        reads, hits = {"first": (6620, 2), "center": (6620, 8), "tail": (8606, 18)}[band.name]
        counts.update(input_get_calls=reads, input_get_misses=reads-hits,
                      input_get_bytes=hits*109*128*128)
    else:
        # Mock the production accounting contract. No such worker invocation took place.
        counts.update(input_get_calls=19090, input_get_misses=998, input_get_bytes=32309706752)
        stats.update(total=18810, active=16, calls=11, chunk_files=len(tiles),
                     encoded_bytes=sum((vol / k).stat().st_size for k in tiles))
    write_json(root / "stats.json", stats)


class Tests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="synthetic controls & ")
        self.addCleanup(temp.cleanup)
        base = Path(temp.name)
        self.src, self.ctrl, self.s = base / "fake.zarr", base / "controls", base / "s"
        artificial_source(self.src)
        self.pin = sample_digest(self.src)
        self.args = ["--input", self.src, "--expect-sha256", self.pin]
        self.m = [self.ctrl / b.name for b in cores.BANDS]

        def fixture_only(root, digest):
            if root != self.src or sample_digest(root) != digest:
                raise ValueError("fixture changed")
        self.enterContext(patch.object(cores, "verify_original", fixture_only))

    def call(self, expected, *args):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cores.main(list(map(str, args)))
        self.assertEqual(rc, expected, buf.getvalue())
        self.assertNotIn(self.pin, buf.getvalue())
        if expected == 2:
            self.assertNotIn(self.src.name, buf.getvalue())
            self.assertNotIn(self.src.parent.name, buf.getvalue())
        return json.loads(buf.getvalue())

    def prepare(self):
        report = self.call(0, "prepare", *self.args, "--out", self.ctrl)
        self.assertEqual([r["active_companions"] for r in report["bands"]], [0, 1, 0])
        self.assertEqual(sum(r["absent"] + r["present"] for r in report["bands"]), 3154)

    def compare(self, code):
        return self.call(code, "compare", *self.args, "--controls", self.ctrl, "--s", self.s)

    def test_geometry(self):
        rows = self.call(0)["coverage"]
        self.assertEqual([r["pairs"] for r in rows], [330, 248, 413])
        self.assertEqual([r["m_y"] for r in rows], [[0, 512], [256, 512], [256, 858]])
        self.assertEqual(cores.starts(858)[-1], 602)
        self.assertEqual(cores.starts(W)[-1], 20975)
        shifted = cores.Band("center", 7040, 7808, 7168, 7424)
        with self.assertRaises(ValueError):
            list(cores.group_pairs(shifted, H, W))

    def test_fresh_and_bound(self):
        self.call(2, "prepare", *self.args[:-1], "0"*64, "--out", self.ctrl)
        self.assertFalse(self.ctrl.exists())
        self.call(2, "prepare", *self.args, "--out", self.src / "collision")
        self.prepare()
        self.call(2, "prepare", *self.args, "--out", self.ctrl)
        payload = self.m[0] / "input.zarr" / "0/0/0"
        payload.write_bytes(bytes(cores.RAW))
        self.call(2, "plan", "--controls", self.ctrl)
        (self.src / "0/0/0").write_bytes(bytes(cores.RAW))
        with self.assertRaises(ValueError):
            cores.project(self.src, self.pin, self.ctrl, False)

    def test_fake_replay_and_prefix(self):
        self.prepare()
        fake = self.ctrl.parent / "echo worker.py"
        fake.write_text("import sys, json\nprint(json.dumps(sys.argv))\n", encoding="ascii")
        self.enterContext(patch.object(cores, "WORKER", fake))
        plan = ["plan", "--controls", self.ctrl]
        all_jobs = self.call(0, *plan)["commands"]
        self.call(2, *plan, "--after", "first")
        for i, (root, b) in enumerate(zip(self.m, cores.BANDS, strict=True)):
            argv = [str(fake), "M", str(root/"input.zarr"), str(root/"bundle"), "2.401",
                    "0", "2", "bf16", str(root/"stats.json")]
            checked = [sys.executable, "-I", "-B", "-u", *argv]
            self.assertEqual(all_jobs[i], checked)
            proc = subprocess.run(checked, capture_output=True, timeout=15, check=True)
            self.assertEqual(json.loads(proc.stdout), argv)
            bundle(root, b)
            self.call(2, *plan)
            if i < 2:
                marker = root / "INCOMPLETE"
                marker.touch()
                self.call(2, *plan, "--after", b.name)
                marker.unlink()
                image = root / "bundle" / "image.png"
                good = image.read_bytes()
                image.write_bytes(good[:-1])
                self.call(2, *plan, "--after", b.name)
                image.write_bytes(good)
                later = self.call(0, *plan, "--after", b.name)["commands"]
                self.assertEqual(later, all_jobs[i+1:])
        self.call(2, *plan, "--after", "center")

    def test_pass_and_incomplete(self):
        self.prepare()
        bundle(self.s)
        for i, (root, b) in enumerate(zip(self.m, cores.BANDS, strict=True)):
            # A different halo and an explicitly stored zero must not affect scored values.
            modified = POINTS + ([(735, 2, 160)] if i == 0 else [])
            bundle(root, b, flat=modified, deep=modified, extra=(i == 0))
        r = self.compare(0)
        self.assertEqual(r["status"], "three_core_match")
        self.assertFalse(r["full_volume_verified"])
        self.assertEqual(r["scored_rows"], 1370)
        flat, deep = r["totals"]["png"], r["totals"]["volume"]
        self.assertEqual((flat["sites"], deep["sites"], deep["evaluated_sites"]),
                         (29086470, 3170425230, 1803361140))
        self.assertEqual((deep["tiles"], deep["encoded_changed"], deep["explicit_vs_fill"]),
                         (54282, 1, 1))
        self.assertEqual((flat["changed"], deep["changed"], deep["unsupported"]), (0, 0, 0))
        for root in [self.s, *self.m]:
            marker = root / "INCOMPLETE"
            marker.touch()
            self.compare(2)
            marker.unlink()
        stats = self.m[0] / "stats.json"
        saved = stats.read_bytes()
        for change in (dict(mode="P"), dict(precision="fp32"), dict(device="different"),
                       dict(batch=True), dict(instrumentation={})):
            write_json(stats, {**json.loads(saved), **change})
            self.compare(2)
        stats.write_bytes(saved)
        stats = self.s / "stats.json"
        saved = stats.read_bytes()
        write_json(stats, {**json.loads(saved), "active": 1, "calls": 1})
        self.compare(2)
        stats.write_bytes(saved)
        with (self.m[0] / "bundle" / "image.png").open("ab") as f:
            f.write(b"unscored but invalid")
        self.compare(2)

    def test_mismatch_and_common_invalid_support(self):
        self.prepare()
        bundle(self.s, flat=[*POINTS, ZERO], deep=[*POINTS, ZERO])
        for root, b in zip(self.m, cores.BANDS, strict=True):
            bundle(root, b, flat=[*POINTS[1:], ZERO], deep=[*POINTS[::2], ZERO])
        r = self.compare(1)
        self.assertEqual(r["failed"], ["first", "center", "tail"])
        self.assertEqual(r["totals"]["png"]["changed"], 1)
        self.assertEqual(r["totals"]["png"]["max_abs"], 255)
        self.assertEqual(r["totals"]["volume"]["changed"], 1)
        self.assertEqual(r["totals"]["volume"]["max_abs"], 100)
        for head in ("png", "volume"):
            self.assertEqual(r["regions"][2][head]["changed"], 0)
            self.assertEqual(r["regions"][2][head]["unsupported"], 1)

    def test_wire_and_padding(self):
        # Tiny independent wire-level fixture. The final tile has just 1 valid site.
        base = self.s.parent / "tiles"
        a, b = base / "left", base / "right"
        for p in [a, b]:
            (p/"volume.zarr").mkdir(parents=True)
        band = cores.Band("test", 0, 257, 0, 257)
        codec = Blosc(cname="zstd", clevel=3, shuffle=2)
        raw = np.zeros((256, 256), dtype="u1")
        raw[0, 0] = 13
        for p in [a, b]:
            (p/"volume.zarr/22.1.1").write_bytes(codec.encode(raw))
        raw[1, 0] = 21
        (b/"volume.zarr/22.1.1").write_bytes(codec.encode(raw))
        report = cores.volume_score(a, b, band, 257, 257)
        self.assertEqual((report["changed"], report["outside"], report["padding"]), (0, 2, 1))
        data = np.random.default_rng(42).integers(0, 256, (256, 256), dtype="u1")
        np.testing.assert_array_equal(data, cores.tile(codec.encode(data), None))

    def test_metadata_rejects_matching_mistakes(self):
        root = self.s
        bundle(root, cores.BANDS[0])
        out = root / "bundle"
        for path in (out / "image.json", out / "volume.zarr/.zattrs"):
            obj = json.loads(path.read_bytes())
            obj["reverse_z"] = 0
            write_json(path, obj)
        with self.assertRaises(ValueError):
            cores.check_meta(out, 768, W)

    def test_one_blank_core(self):
        self.prepare()
        bundle(self.s, deep=POINTS[::2])
        for root, b in zip(self.m, cores.BANDS, strict=True):
            bundle(root, b, deep=POINTS[::2])
        r = self.compare(3)
        self.assertEqual((r["status"], r["blank"]), ("inconclusive_blank", ["center"]))


if __name__ == "__main__":
    unittest.main()
