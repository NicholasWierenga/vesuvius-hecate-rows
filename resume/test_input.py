# SPDX-License-Identifier: MIT
"""Synthetic NPY input identity checks. No model, provider or scan required."""
import hashlib
import os
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest import mock

from resume import command


class InputIdentity(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(prefix="rows-input-")
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name).resolve() / "synthetic.npy"
        # NPY 1.0 with a 128-byte aligned payload of 16 x 2 x 3 uint8 samples.
        header = b"{'descr': '|u1', 'fortran_order': False, 'shape': (16, 2, 3), }".ljust(117) + b"\n"
        self.data = b"\x93NUMPY\x01\x00" + len(header).to_bytes(2, "little") + header + bytes(range(96))
        self.digest = hashlib.sha256(self.data).hexdigest()
        self.path.write_bytes(self.data)
        with self.path.open("rb") as stream:
            self.fd_info = os.fstat(stream.fileno())

    def changed(self, info, **kwargs):
        fields = {key: getattr(info, key) for key in dir(info) if key.startswith("st_")}
        fields.setdefault("st_file_attributes", 0)
        fields.update(kwargs)
        return SimpleNamespace(**fields)

    def test_same_size_edit_requires_new_digest(self):
        self.assertEqual(command._checked_input(self.path, self.digest)["sha256"], self.digest)
        edited = self.data[:-1] + bytes([self.data[-1] ^ 1])
        with self.path.open("r+b") as stream:
            stream.seek(-1, os.SEEK_END)
            self.assertEqual(stream.write(edited[-1:]), 1)
        self.assertEqual(self.path.stat().st_size, len(self.data))
        with self.assertRaisesRegex(ValueError, r"^Input digest mismatch\.$"):
            command._checked_input(self.path, self.digest)
        current = hashlib.sha256(edited).hexdigest()
        self.assertEqual(command._checked_input(self.path, current),
                         {"kind": "npy-file-v1", "bytes": len(edited), "sha256": current})

    def test_fresh_npy_identity_and_pin(self):
        expected = {"kind": "npy-file-v1", "bytes": len(self.data), "sha256": self.digest}
        self.assertEqual(command._checked_input(self.path), expected)
        self.assertEqual(command._checked_input(self.path, self.digest), expected)
        wrong = ("1" if self.digest[0] == "0" else "0") + self.digest[1:]
        with self.assertRaisesRegex(ValueError, r"^Input digest mismatch\.$"):
            command._checked_input(self.path, wrong)

    def test_stable_cross_source_ctime_difference(self):
        other = self.path.lstat().st_ctime_ns + 1000
        shifted = self.changed(self.fd_info, st_ctime_ns=other)
        with mock.patch.object(os, "fstat", return_value=shifted):
            if os.name == "nt":
                self.assertEqual(command._checked_input(self.path, self.digest)["sha256"], self.digest)
            else:
                with self.assertRaises(ValueError):
                    command._checked_input(self.path, self.digest)

    @unittest.skipUnless(os.name == "nt", "Windows birth time")
    def test_wrong_descriptor_birthtime(self):
        leaf = self.path.lstat()
        wrong = self.changed(self.fd_info, st_ctime_ns=leaf.st_ctime_ns,
                             st_birthtime_ns=leaf.st_birthtime_ns + 1000)
        with mock.patch.object(os, "fstat", return_value=wrong):
            with self.assertRaises(ValueError):
                command._checked_input(self.path, self.digest)

    def test_descriptor_time_and_inode_changes(self):
        clean = self.changed(self.fd_info)
        with mock.patch.object(os, "fstat", return_value=clean):
            self.assertEqual(command._checked_input(self.path, self.digest)["sha256"], self.digest)
        for field in ("st_ctime_ns", "st_ino"):
            other = self.changed(clean, **{field: getattr(clean, field) + 1})
            for at in (0, 1):
                with self.subTest(field=field, sample=at + 1):
                    observations = [clean, clean]
                    observations[at] = other
                    with mock.patch.object(os, "fstat", side_effect=observations) as probe:
                        with self.assertRaises(ValueError):
                            command._checked_input(self.path, self.digest)
                    self.assertGreaterEqual(probe.call_count, at + 1)

    def test_final_leaf_time_and_parent_identity(self):
        original = type(self.path).lstat
        for target, field in ((self.path, "st_ctime_ns"), (self.path.parent, "st_ino")):
            with self.subTest(field=field):
                before = original(target)
                altered = self.changed(before, **{field: getattr(before, field) + 1})
                visits = 0

                def lstat(node):
                    nonlocal visits
                    info = original(node)
                    if node == target:
                        visits += 1
                        if visits == 2:
                            return altered
                    return info

                with mock.patch.object(type(self.path), "lstat", lstat):
                    with self.assertRaises(ValueError):
                        command._checked_input(self.path, self.digest)
                self.assertEqual(visits, 2)

    def test_simulated_links_refused_before_open(self):
        original = Path.lstat
        for target, attrs in ((self.path, {"st_nlink": 2}),
                              (self.path, {"st_mode": stat.S_IFLNK | 0o777}),
                              (self.path.parent, {"st_file_attributes": 0x400})):
            altered = mock.Mock(return_value=self.changed(original(target), **attrs))

            def simulate(node):
                info = original(node)
                return altered() if node == target else info

            with self.subTest(attrs=attrs), mock.patch.object(Path, "lstat", simulate):
                with mock.patch("builtins.open") as opened:
                    self.assertRaises(ValueError, command._checked_input, self.path, self.digest)
                    altered.assert_called()
                    opened.assert_not_called()
