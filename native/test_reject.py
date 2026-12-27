# SPDX-License-Identifier: MIT
"""Run python -I -B native/test_reject.py. Generated receipts and in-process argv only."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cores
import run
import verify_source


class PlanReceipt(unittest.TestCase):
    def test_failed_stdout_keeps_preparation_incomplete(self):
        from test_cores import artificial_source, sample_digest

        class Blocked(StringIO):
            def flush(self):
                raise BrokenPipeError("simulated output failure")

        base = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="failed stdout ")))
        src, controls = base / "array", base / "controls"
        artificial_source(src)
        args = ["prepare", "--input", str(src), "--out", str(controls),
                "--expect-sha256", sample_digest(src)]
        with patch.object(cores, "verify_original"), redirect_stdout(Blocked()):
            self.assertEqual(cores.main(args), 2)
        self.assertTrue((controls/"INCOMPLETE").is_file())
        with self.assertRaisesRegex(ValueError, "incomplete"):
            cores.replay_plan(controls)

    def test_receipt_readback_failure_blocks_plans(self):
        from test_cores import artificial_source, sample_digest

        base = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="generated partial ")))
        src, controls = base / "array", base / "controls"
        artificial_source(src)
        pin = sample_digest(src)
        original = cores.read

        def fail_readback(path, *args):
            if path.name == "prepared.json":
                raise OSError("generated readback failure")
            return original(path, *args)

        with patch.object(cores, "verify_original"), patch.object(cores, "read", fail_readback):
            with self.assertRaises(OSError):
                cores.project(src, pin, controls, True)
        self.assertTrue((controls/"prepared.json").is_file())
        self.assertTrue((controls/"INCOMPLETE").is_file())
        with self.assertRaisesRegex(ValueError, "incomplete"):
            cores.replay_plan(controls)

    def test_malformed_receipts_never_produce_commands(self):
        from test_cores import artificial_source, sample_digest

        base = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="generated plan ")))
        src, controls = base / "array", base / "controls"
        artificial_source(src)
        expected = sample_digest(src)
        with patch.object(cores, "verify_original") as fixture:
            cores.project(src, expected, controls, True)
            fixture.assert_called_once_with(src, expected)
        path = controls / "prepared.json"
        original = path.read_bytes()
        # Construct argument lists once as a positive control. No worker is called.
        self.assertEqual(len(cores.replay_plan(controls)["commands"]), 3)
        checked = cores.replay_plan(controls, expected=expected)
        self.assertEqual(len(checked["commands"]), 3)
        with self.assertRaisesRegex(ValueError, "parent"):
            cores.replay_plan(controls, expected="0"*64)
        cases = [
            ("missing parent", lambda r: r.pop("parent")),
            ("extra root key", lambda r: r.update(extra=1)),
            ("extra band key", lambda r: r["bands"][0].update(extra=1)),
            ("negative count", lambda r: r["bands"][1].update(present=-1)),
            ("wrong total", lambda r: r["bands"][2].update(absent=0)),
            ("float count", lambda r: r["bands"][0].update(present=1.0)),
            ("boolean count", lambda r: r["bands"][0].update(present=True)),
        ]
        for name, change in cases:
            with self.subTest(name=name):
                receipt = json.loads(original)
                change(receipt)
                path.write_bytes(cores.canonical(receipt) + b"\n")
                with patch.object(cores, "commands", side_effect=AssertionError("planned M")) as build:
                    with self.assertRaises(ValueError):
                        cores.replay_plan(controls)
                    build.assert_not_called()


class ArgumentRejection(unittest.TestCase):
    digest = "ab" * 32

    def rejected(self, module, boundary, args):
        err = StringIO()
        with (self.subTest(tool=module.__name__, args=args),
              patch.object(sys, "argv", [module.__name__ + ".py", *args]),
              patch.object(module, boundary, side_effect=AssertionError("parsed unsafe argv")) as gate,
              redirect_stderr(err), redirect_stdout(StringIO())):
            with self.assertRaises(SystemExit) as stop:
                module.main()
            self.assertEqual(stop.exception.code, 2)
            self.assertTrue(err.getvalue().strip())
            gate.assert_not_called()

    def test_prepare_and_launcher(self):
        for module, boundary, mode in ((cores, "local", "prepare"), (run, "execute", "--check")):
            args = [mode, "--input", "root A", "--out", "root B", "--expect-sha256", self.digest]
            for key, value in (("--input", "root C"), ("--out", "root D"),
                               ("--expect-sha256", "92" * 32)):
                self.rejected(module, boundary, [*args, f"{key}={value}"])
            for key in ("--input", "--out"):
                i = args.index(key) + 1
                for blank in ("", "  "):
                    self.rejected(module, boundary, [*args[:i], blank, *args[i+1:]])

    def test_plan_and_compare(self):
        args = ["plan", "--controls", "control root"]
        self.rejected(cores, "local", [*args, "--after", "first", "--after=center"])
        self.rejected(cores, "local", [*args, "--controls", "other"])
        self.rejected(cores, "local", ["plan", "--controls="])
        args = ["compare", "--controls", "controls", "--input", "source",
                "--expect-sha256", self.digest, "--s", "result"]
        self.rejected(cores, "local", [*args, "--s", "second"])
        self.rejected(cores, "local", [*args[:-1], " "])

    def test_standalone_verifier(self):
        pin = ["--expect-sha256", self.digest]
        for args in (["root", *pin, "--expect-sha256=" + "92" * 32], ["", *pin], ["  ", *pin]):
            self.rejected(verify_source, "verify", args)


if __name__ == "__main__":
    unittest.main()
