# SPDX-License-Identifier: MIT
"""Generated containment and failed-lookup cases. No jobs or external inputs."""

import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE if (HERE / "cores.py").is_file() else HERE / "native"))
import cores


@contextlib.contextmanager
def denied_lookup(target):
    """Make only this lookup inaccessible, including on systems running as admin."""
    seen = []

    def wrap(original):
        def lookup(path, *args, **kwargs):
            if isinstance(path, (str, os.PathLike)) and Path(path) == target:
                seen.append(target)
                raise PermissionError("synthetic denial")
            return original(path, *args, **kwargs)

        return lookup

    with patch.object(Path, "lstat", wrap(Path.lstat)), patch.object(os, "lstat", wrap(os.lstat)):
        yield seen


class Boundaries(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = cls.enterClassContext(tempfile.TemporaryDirectory(prefix="generated boundary "))
        cls.base = Path(temp).resolve()
        cls.native = cls.base / "software" / "native"
        cls.native.mkdir(parents=True)
        cls.source = cls.base / "long generated input name"
        (cls.source / "0" / "0").mkdir(parents=True)
        header = dict(zarr_format=2, shape=[109, 256, 256], chunks=[109, 128, 128],
                      dtype="|u1", compressor=None, filters=None, order="C",
                      fill_value=0, dimension_separator="/")
        (cls.source / ".zarray").write_text(json.dumps(header), encoding="ascii")
        (cls.source / "0" / "0" / "0").write_bytes(bytes(109 * 128 * 128))

    def setUp(self):
        self.enterContext(patch.object(cores, "HERE", self.native))
        self.enterContext(patch.object(cores, "verify_original", return_value=None))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.enterContext(contextlib.redirect_stderr(io.StringIO()))

    def args(self, out, source=None):
        return ["prepare", "--input", str(source or self.source),
                "--expect-sha256", "a" * 64, "--out", str(out)]

    def refused(self, dest, source=None):
        before = set(dest.iterdir()) if dest.is_dir() else None
        with patch.object(cores, "project_band", side_effect=AssertionError("projection reached")) as band:
            self.assertEqual(cores.main(self.args(dest, source)), 2)
            band.assert_not_called()
        if before is None:
            self.assertFalse(dest.exists())
        else:
            self.assertEqual(set(dest.iterdir()), before)

    def test_equal_or_nested(self):
        for dest in (self.source, self.source / "child", self.native / "child"):
            with self.subTest(dest=dest.name, parent=dest.parent.name):
                self.refused(dest)

    @unittest.skipUnless(os.name == "nt", "Windows short names only")
    def test_short_input_alias(self):
        import ctypes
        from ctypes import wintypes
        short = ctypes.WinDLL("kernel32", use_last_error=True).GetShortPathNameW
        short.argtypes = (wintypes.LPCWSTR, wintypes.LPWSTR, wintypes.DWORD)
        short.restype = wintypes.DWORD
        buf = ctypes.create_unicode_buffer(32768)
        size = short(str(self.source), buf, len(buf))
        if not 0 < size < len(buf) or Path(buf.value) == self.source:
            self.skipTest("no distinct short spelling available for this temporary directory")
        alias = Path(buf.value)
        self.assertTrue(alias.samefile(self.source))
        self.refused(self.source / "alias-child", alias)

    def test_missing_or_duplicate_flags(self):
        args = self.args(self.base / "unused")
        for bad in (args[:-2], args + ["--out", str(self.base / "other")],
                    args + ["--expect-sha256=" + "b" * 64]):
            with self.subTest(flag=bad[-1]), patch.object(cores, "project") as project:
                with self.assertRaises(SystemExit) as exc:
                    cores.main(bad)
                self.assertEqual(exc.exception.code, 2)
                project.assert_not_called()

    def test_denied_source_key_is_not_fill(self):
        # The same missing key is a normal zero fill when its absence can be established.
        band = cores.Band("first", 0, 256, 0, 256)
        with patch.multiple(cores, H=256, W=256, BANDS=(band,)):
            self.assertEqual(cores.main(self.args(self.base / "good")), 0)
            out = self.base / "denied"
            with denied_lookup(self.source / "0" / "0" / "1") as seen:
                self.assertEqual(cores.main(self.args(out)), 2)
                self.assertTrue(seen)
            self.assertFalse((out / "prepared.json").exists())

    def test_denied_marker_stops_planning(self):
        controls = self.base / "plan"
        controls.mkdir()
        with denied_lookup(controls / "INCOMPLETE") as seen, patch.object(cores, "document") as read:
            self.assertEqual(cores.main(["plan", "--controls", str(controls)]), 2)
            self.assertTrue(seen)
            read.assert_not_called()


if __name__ == "__main__":
    unittest.main()
