"""One explicit job per invocation. No worker, model or real input is used."""
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run


class TestDispatch(unittest.TestCase):
    def setUp(self):
        tmp = self.enterContext(TemporaryDirectory())
        self.base = Path(tmp).resolve()
        self.src = self.base / "input & source"
        self.out = self.base / "new result"
        self.src.mkdir()
        self.pin = sha256(b"synthetic input identity").hexdigest()
        self.enterContext(patch.object(run, "ROOT", self.base / "fake checkout"))
        run.ROOT.mkdir()
        for name in ("validate_source", "check_software", "resources", "dispatch", "audit"):
            fake = self.enterContext(patch.object(run, name, autospec=True))
            fake.return_value = 0 if name == "dispatch" else {}
            setattr(self, name, fake)

    def paths(self, *, src=None, out=None, pin=None):
        return ["--input", str(src or self.src), "--out", str(out or self.out),
                "--expect-sha256", self.pin if pin is None else pin]

    def invoke(self, *args, status=0):
        stdout, stderr = StringIO(), StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            try:
                code = run.main(list(args))
            except SystemExit as exc:
                self.assertEqual(exc.code, 2)
                code = 2
        self.assertEqual(code, status, stderr.getvalue())
        if status:
            self.assertTrue(stderr.getvalue().strip())
        else:
            self.assertIsInstance(json.loads(stdout.getvalue()), dict)

    def test_plan_and_check_do_not_start_or_create(self):
        self.invoke()
        self.validate_source.assert_not_called()
        self.invoke("--check", *self.paths())
        self.validate_source.assert_called_once_with(self.src, self.pin)
        self.check_software.assert_called_once_with(None)
        self.resources.assert_called_once_with(self.out.parent, False)
        self.dispatch.assert_not_called()
        self.audit.assert_not_called()
        self.assertFalse(self.out.exists())

    def check_job(self, method, worker, timeout, *extra):
        def stopped_at_boundary(cmd, dest, timeout):
            self.assertTrue(dest.is_dir())
            self.assertTrue((dest / "INCOMPLETE").is_file())
            return 0

        def stopped_at_audit(dest, method, src):
            print("simulated worker audit progress")
            self.assertEqual(src, self.src)
            self.assertTrue((dest / "INCOMPLETE").is_file())
            return dict(active=4, calls=2, chunk_files=5, encoded_bytes=200)

        self.dispatch.side_effect = stopped_at_boundary
        self.audit.side_effect = stopped_at_audit
        self.invoke("--run", method, *self.paths(), *extra)
        expected = [sys.executable, "-I", "-B", "-u", str(run.ROOT / worker),
                    method, str(self.src), str(self.out / "bundle"),
                    "2.401", "0", "2", "bf16", str(self.out / "stats.json")]
        self.validate_source.assert_called_once_with(self.src, self.pin)
        self.check_software.assert_called_once_with(method)
        self.resources.assert_called_once_with(self.out.parent, True)
        self.dispatch.assert_called_once_with(expected, self.out, timeout)
        self.audit.assert_called_once_with(self.out, method, self.src)
        self.assertTrue(self.out.is_dir())
        self.assertFalse((self.out / "INCOMPLETE").exists())

    def test_failed_protocol_before_marker_clear(self):
        self.dispatch.return_value = False
        self.invoke("--run", "C", *self.paths(), status=1)
        self.audit.assert_not_called()
        self.assertTrue((self.out / "INCOMPLETE").is_file())
        for i, bad in enumerate((None, {}, {"active": float("nan")})):
            out = self.base / f"bad audit {i}"
            self.dispatch.return_value = 0
            self.audit.return_value = bad
            self.invoke("--run", "S", *self.paths(out=out), status=1)
            self.assertTrue((out / "INCOMPLETE").is_file())

    def test_explicit_s(self):
        self.check_job("S", "bench/worker.py", 5400)

    def test_explicit_c(self):
        self.check_job("C", "carry_case/c_worker.py", 1, "--timeout-seconds", "1")

    def test_explicit_upper_bound(self):
        self.check_job("C", "carry_case/c_worker.py", 5400, "--timeout-seconds", "5400")

    def test_invalid_arguments(self):
        for args in (["--check", "--run", "C", *self.paths()],
                     ["--run", "both", *self.paths()], ["--check"],
                     ["--run=S", "--run", "C", *self.paths()], ["--check", "--check", *self.paths()],
                     ["--check", *self.paths(), "--timeout-seconds", "5"],
                     ["--run", "S", *self.paths(), "--timeout-seconds", "0"],
                     ["--run", "C", *self.paths(), "--timeout-seconds", "5401"]):
            with self.subTest(args=args):
                self.invoke(*args, status=2)
        self.dispatch.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_invalid_paths_preserve_existing_files(self):
        occupied = self.base / "occupied"
        occupied.mkdir()
        marker = occupied / "keep"
        marker.write_bytes(b"unchanged")
        for args in (self.paths(out=occupied), self.paths(out=marker),
                     self.paths(out=self.src / "inside"), self.paths(out=run.ROOT / "inside"),
                     self.paths(out=self.base / "absent" / "job"),
                     self.paths(src=self.base / "missing")):
            with self.subTest(args=args):
                self.invoke("--run", "S", *args, status=1)
        self.dispatch.assert_not_called()
        self.assertEqual(marker.read_bytes(), b"unchanged")
        self.assertEqual(list(occupied.iterdir()), [marker])
        for p in (self.out, self.src / "inside", run.ROOT / "inside", self.base / "absent"):
            self.assertFalse(p.exists())

    def test_unverifiable_input(self):
        self.validate_source.side_effect = ValueError("synthetic input mismatch")
        self.invoke("--run", "C", *self.paths(), status=1)
        self.validate_source.assert_called_once_with(self.src, self.pin)
        self.dispatch.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_worker_failure_kept_and_no_retry(self):
        self.dispatch.return_value = 7
        self.invoke("--run", "S", *self.paths(), status=1)
        self.assertTrue((self.out / "INCOMPLETE").is_file())
        self.invoke("--run", "S", *self.paths(), status=1)
        self.dispatch.assert_called_once()
        self.audit.assert_not_called()

    def test_audit_failure_propagates(self):
        self.audit.side_effect = ValueError("synthetic audit failure")
        self.invoke("--run", "C", *self.paths(), status=1)
        self.dispatch.assert_called_once()
        self.audit.assert_called_once_with(self.out, "C", self.src)
        self.assertTrue((self.out / "INCOMPLETE").is_file())


if __name__ == "__main__":
    unittest.main()
