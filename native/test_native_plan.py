"""Run python -B native/test_native_plan.py. Uses only the standard library."""
import builtins
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

_real_import = builtins.__import__


def lightweight(name, *args, **kwargs):
    if name.partition(".")[0] in {"numpy", "torch", "zarr", "numcodecs", "PIL", "hecate"}:
        raise AssertionError("unexpected planning dependency: " + name)
    return _real_import(name, *args, **kwargs)


with patch.object(sys, "path", sys.path.copy()), patch("builtins.__import__", lightweight):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import run


DIGEST = "ab" * 32  # generated test value, never a source identity
SHAPE = [109, 14682, 21231]
REPORT = dict(sha256=DIGEST, present=18092, absent=998, bytes=32309706752, shape=SHAPE)


class Platform(unittest.TestCase):
    def test_linux_checks_no_runtime_or_input(self):
        with patch.object(sys, "platform", "linux"), patch.object(run, "companions"), \
             patch.object(run.importlib.util, "find_spec") as lookup:
            for method in (None, "S", "C"):
                with self.subTest(method=method), self.assertRaisesRegex((RuntimeError, ValueError), "Windows x64"):
                    run.check_software(method)
            lookup.assert_not_called()


class MissingHelper(unittest.TestCase):
    def test_missing_output_audit_precedes_input_and_workers(self):
        tmp = self.enterContext(tempfile.TemporaryDirectory())
        base = Path(tmp)
        src, dst = base/"test source", base/"new job"
        src.mkdir()
        self.enterContext(patch.object(run, "HERE", base))
        self.enterContext(patch.object(run, "ROOT", base/"checkout"))
        verify = self.enterContext(patch.object(run, "validate_source"))
        spawn = self.enterContext(patch("subprocess.Popen", side_effect=AssertionError("job launch")))
        for action in (["--check"], ["--run", "S"], ["--run", "C"]):
            with redirect_stderr(StringIO()) as err, redirect_stdout(StringIO()) as out:
                rc = run.main(action + ["--input", str(src), "--out", str(dst), "--expect-sha256", DIGEST])
            self.assertEqual(rc, 1)
            self.assertIn("check_result.py", err.getvalue())
            self.assertEqual(out.getvalue(), "")
            self.assertFalse(dst.exists())
        verify.assert_not_called()
        spawn.assert_not_called()


class NativePlan(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.src, self.out = self.root / "source folder", self.root / "new output"
        self.src.mkdir()
        self.paths = ["--input", str(self.src), "--out", str(self.out),
                      "--expect-sha256", DIGEST]
        self.verifier = self.enterContext(patch.object(run, "verify_source"))
        self.enterContext(patch.object(run, "check_software"))
        self.enterContext(patch("subprocess.Popen", side_effect=AssertionError("job launch")))
        self.enterContext(patch("builtins.__import__", lightweight))

    def invoke(self, args):
        self.stdout, self.stderr = StringIO(), StringIO()
        with redirect_stdout(self.stdout), redirect_stderr(self.stderr):
            return run.main(args)

    def test_dry_without_source_or_runtime(self):
        with patch.object(run, "verify_source", None):
            self.assertEqual(self.invoke([]), 0)
        self.assertEqual(self.stderr.getvalue(), "")
        report = json.loads(self.stdout.getvalue())
        expected = dict(mode="dry", shape=SHAPE, spacing_um=2.401, selected=[22, 86],
                        evaluated=[23, 85], stride=128, batch=2, precision="bf16",
                        reverse=False, windows=18810, groups=9405, input_requests=19090,
                        stored=18092, missing=998, source_bytes=32309706752,
                        evaluated_chunks=298468, arrays_bytes={"S": 2536364416, "C": 2899146624},
                        workspace_gib=22, reserve_gib=40, min_ram_gib=32)
        self.assertEqual({k: report[k] for k in expected}, expected)
        self.assertIs(report["reverse"], False)

    def test_help_without_verifier(self):
        with patch.object(run, "verify_source", None), self.assertRaises(SystemExit) as exc:
            self.invoke(["--help"])
        self.assertEqual(exc.exception.code, 0)
        self.assertIn("--check", self.stdout.getvalue())

    def test_invalid_cli_never_reaches_source(self):
        paths = self.paths
        check, start = ["--check", *paths], ["--run", "S", *paths]
        timeout = ["--timeout-seconds", "30"]
        cases = [paths, ["--check", *start], ["--run", "D", *paths], timeout, check + timeout,
                 ["--check", "--input", "", *paths[2:]],
                 ["--batch-size", "1"], ["--precision", "fp32"], ["--reverse"], ["--stride", "1"]]
        for mode in (["--check"], ["--run", "C"]):
            cases.extend(mode + paths[:i] + paths[i+2:] for i in range(0, len(paths), 2))
        cases.extend(start + ["--timeout-seconds", v] for v in ("0", "5401", "1.5"))
        cases.extend(check[:-1] + [v] for v in (DIGEST.upper(), DIGEST[:-1], "g" * 64))
        for args in cases:
            with self.subTest(args=args):
                with self.assertRaises(SystemExit) as exc:
                    self.invoke(args)
                self.assertEqual(exc.exception.code, 2)
                self.assertTrue(self.stderr.getvalue().strip())
                self.verifier.verify.assert_not_called()
                self.assertFalse(self.out.exists())

    def test_exact_report_required(self):
        verify = self.verifier.verify
        verify.return_value = REPORT.copy()
        self.assertEqual(run.validate_source(self.src, DIGEST), REPORT)
        verify.assert_called_once()
        bad = [dict(REPORT, shape=SHAPE[::-1]), dict(REPORT, shape=[109.0, *SHAPE[1:]]),
               dict(REPORT, sha256="7" * 64)]
        for key in ("present", "absent", "bytes"):
            bad.extend(REPORT | {key: v} for v in (REPORT[key] + 1, float(REPORT[key])))
        bad.extend({k: v for k, v in REPORT.items() if k != missing} for missing in REPORT)
        for report in bad:
            with self.subTest(report=report), self.assertRaises(ValueError):
                verify.return_value = report
                run.validate_source(self.src, DIGEST)

    def test_noncanonical_expected_digest(self):
        for digest in (DIGEST.upper(), DIGEST + "0", "g" * 64):
            with self.subTest(digest=digest), self.assertRaises(ValueError):
                self.verifier.verify.return_value = dict(REPORT, sha256=digest)
                run.validate_source(self.src, digest)

    def test_mismatch_is_runtime_error_without_output(self):
        self.verifier.verify.return_value = dict(REPORT, absent=997)
        self.assertEqual(self.invoke(["--check", *self.paths]), 1)
        self.verifier.verify.assert_called_once()
        self.assertTrue(self.stderr.getvalue().strip())
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
