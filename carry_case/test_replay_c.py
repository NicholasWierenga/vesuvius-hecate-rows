"""Standard-library launcher checks using simulated dispatch and generated receipts."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import replay_c as c

c.check_sources(c.PINS)
sys.path.insert(0, str(c.ROOT / "extension"))
import replay

IDS = {"whole": "a" * 64, "strip": "b" * 64}
OPTIONS = ["--run", "--whole", IDS["whole"], "--strip", IDS["strip"]]
MATCH = dict(ok=True, nonempty_arrays=[2, 2], file_digest_mismatches=0)


class CommandLine(unittest.TestCase):
    def test_plans(self):
        def plan(*argv):
            text = StringIO()
            with redirect_stdout(text), patch.object(c, "run") as run, patch.object(sys, "path", sys.path[:]):
                c.main(argv)
                run.assert_not_called()
            return text.getvalue().replace("\\", "/")

        strip = plan()
        self.assertEqual(strip, plan("--field", "strip"))
        order = "After whole-P whole-S whole-D strip-S strip-D strip-P compare "
        self.assertEqual(strip, order + "strip-C to strip-S\n"
                         "Worker arguments: C fine.zarr strip-C/bundle 2.399 0 2 bf16 strip-C/stats.json\n")
        self.assertEqual(plan("--field", "whole"), order + "whole-C to whole-S\n"
                         "Worker arguments: C coarse.zarr whole-C/bundle 9.604 1 8 bf16 whole-C/stats.json\n")

    def test_explicit_opt_in(self):
        for case, extra in (("strip", []), ("whole", ["--field", "whole"])):
            with patch.object(c, "run") as run, patch.object(sys, "path", sys.path[:]):
                c.main(OPTIONS + extra)
                run.assert_called_once()
                module, field, args = run.call_args.args
                self.assertIs(module, replay)
                self.assertIs(field, replay.FIELDS[case])
                self.assertEqual(args.field, case)

    def test_reject_bad_arguments_and_pins(self):
        for argv in (["--field", "both"], ["--f", "whole"], OPTIONS[1:], OPTIONS[:3],
                     OPTIONS[:-1] + ["AB" * 32], OPTIONS[:-1] + ["a" * 63]):
            with self.subTest(argv=argv), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as error:
                c.main(argv)
            self.assertEqual(error.exception.code, 2)
        with patch.object(c, "PINS", {"extension/replay.py": "0" * 64}), self.assertRaisesRegex(
                ValueError, "unexpected code"):
            c.main([])


def write(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream)


class Dispatch(unittest.TestCase):
    def simulate(self, case="whole", *, failure=None, before=False, stale=None, identity=None,
                 monitor=None, stats=None, comparison=None, disk=12 * 2**30, exists=False, counts=(1, 1)):
        """Use a temporary checkout marker, six generated receipts and an inert worker substitute."""
        with TemporaryDirectory() as temp:
            base = Path(temp).resolve()
            root, jobs, out = base / "checkout", base / "jobs", base / "out"
            (root / "temp/cache").mkdir(parents=True)
            out.mkdir()
            dest = out / f"{case}-C"
            if exists:
                dest.mkdir()
            for name, (key, mode) in replay.JOBS.items():
                folder = jobs / name
                folder.mkdir(parents=True)
                f = replay.FIELDS[key]
                first = f.order[0]
                write(folder / "job.json", dict(ok=name != stale, method=mode, shape=f.shape,
                      pitch=float(f.pitch), reverse=f.reverse, addressed=IDS[key],
                      reference=None if first == mode else first))
                write(folder / "monitor.json", {"exit": 0})
                if mode != first:
                    write(folder / "compare.json", MATCH)

            field = replay.FIELDS[case]
            args = SimpleNamespace(field=case, inputs=base / "inputs", jobs=jobs, out=out, **IDS)
            array, pitch, rev, batch, tail, seconds = (
                ("coarse.zarr", "9.604", "1", "8", 32, 635) if case == "whole" else
                ("fine.zarr", "2.399", "0", "2", 128, 360))
            src, ref, bundle = args.inputs / array, jobs / f"{case}-S/bundle", dest / "bundle"
            common = dict(batch=int(batch), precision="bf16", total=5, active=4, calls=2, stripes_read=2,
                          evaluated_chunks=3, chunk_files=1, encoded_bytes=1, instrumentation=dict(
                              input_get_calls=2, input_get_unique=2, input_get_misses=1, input_get_bytes=4))
            write(ref.parent / "stats.json", dict(common, mode="S"))
            fake_python = base / "inert.txt"
            fake_python.touch()

            def measure(*args, **kwargs):
                bundle.mkdir()
                (bundle / "marker").write_bytes(b"x")
                result = dict(common, mode="C", worker_mode="S", carry_tail_rows=tail, peak_reserved=12 * 2**30)
                write(dest / "stats.json", {**result, **(stats or {})})
                return dict({"exit": 0, "peak_tree_bytes": 23 * 2**29}, **(monitor or {}))

            launch = SimpleNamespace(PYTHON=fake_python, ENV={}, measure=Mock(side_effect=measure),
                                     get=lambda p: json.loads(p.read_bytes()), write=write,
                                     compare=Mock(return_value={**MATCH, **(comparison or {})}))
            modules = dict(launch=launch, compare=SimpleNamespace(profile=lambda p: p),
                           psutil=SimpleNamespace(Process=lambda: SimpleNamespace(cpu_affinity=lambda *a: [0])))
            with (patch.dict(sys.modules, modules), patch.object(c, "ROOT", root),
                  patch.object(c, "os", SimpleNamespace(name="nt", path=os.path, environ={})),
                  patch.object(c.shutil, "disk_usage", return_value=SimpleNamespace(free=disk)),
                  patch.object(replay, "power") as power, redirect_stdout(StringIO()),
                  patch.object(replay, "verify", return_value=identity or IDS[case]) as verify,
                  patch.object(replay, "check_export", side_effect=counts) as check):
                if failure:
                    with self.assertRaisesRegex(ValueError, failure):
                        c.run(replay, field, args)
                    self.assertEqual(launch.measure.call_count, 0 if before else 1)
                    self.assertFalse((dest / "job.json").exists())
                    return
                c.run(replay, field, args)
            cmd = [fake_python, "-B", "-u", c.WORKER, "C", src, bundle, pitch, rev, batch, "bf16",
                   dest / "stats.json"]
            launch.measure.assert_called_once_with(cmd, dest, dest / "tmp", dest / "log.txt", {}, timeout=seconds)
            launch.compare.assert_called_once_with(ref, bundle)
            verify.assert_called_once_with(src, field)
            self.assertEqual(check.call_args_list, [call(ref, field), call(bundle, field)])
            self.assertEqual(power.call_count, 3)
            result = launch.get(dest / "job.json")
            self.assertEqual((result["method"], result["reference"], result["addressed"]), ("C", "S", IDS[case]))
            self.assertEqual((result["shape"], result["reverse"], result["pitch"]),
                             (list(field.shape), bool(int(rev)), float(pitch)))
            self.assertEqual((result["ok"], result["stored_chunks"], result["output_bytes"]), (True, 1, 1))

    def test_both_dispatches(self):
        for case in ("strip", "whole"):
            with self.subTest(case=case):
                self.simulate(case)

    def test_preflight_stops_before_dispatch(self):
        self.simulate(stale="strip-P", failure="failed strip-P", before=True)
        self.simulate("strip", stale="whole-S", failure="failed whole-S", before=True)
        self.simulate(exists=True, failure="fresh output", before=True)
        self.simulate(counts=(2, 1), failure="wrong S reference", before=True)
        self.simulate(disk=12 * 2**30 - 1, failure="free disk", before=True)
        self.simulate(identity=IDS["strip"], failure="whole identity changed", before=True)

    def test_failed_controls_never_write_success(self):
        for bad in (dict(exit=1), dict(stopped="timeout"), dict(peak_tree_bytes=23 * 2**29 + 1)):
            self.simulate(monitor=bad, failure="worker stopped")
        for bad in (dict(mode="S"), dict(worker_mode="P"), dict(batch=2), dict(carry_tail_rows=128),
                    dict(precision="fp32"), dict(peak_reserved=12 * 2**30 + 1)):
            self.simulate(stats=bad, failure="worker checks")
        self.simulate(stats=dict(calls=3), failure="activity counts")
        self.simulate(stats=dict(instrumentation={"input_get_calls": 3}), failure="activity counts")
        self.simulate(counts=(1, 2), failure="wrong C chunk count")
        for bad in (dict(ok=False), dict(file_digest_mismatches=1), dict(nonempty_arrays=[2, 1])):
            self.simulate(comparison=bad, failure="differ or contain an empty output")


if __name__ == "__main__":
    unittest.main()
