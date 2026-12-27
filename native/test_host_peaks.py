"""Portable fixture tests for opt-in Windows peak reporting. No child or GPU."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import host_peaks as hp
import job_guard as guard
import run


class FakeKernel:
    """Two synthetic identities with different peak times. Values are bytes."""
    def __init__(self):
        self.OpenProcess = Mock(side_effect=lambda rights, inherit, pid: 2**33 + pid.value)
        self.ids = [1, 2]
        self.memory = {1: (7, 10), 2: (20, 26)}
        self.query_ok = self.member = True
        self.total, self.active, self.terminated = 2, 0, 0
        self.process, self.job = 40, 63
        self.wait = 258
        self.closed = []

    def IsProcessInJob(self, handle, job, inside):
        inside._obj.value = self.member
        return True

    def QueryInformationJobObject(self, job, kind, ptr, size, length):
        data = ptr._obj
        length._obj.value = size
        if kind == 3:
            data.copied = min(len(self.ids), 64)
            data.assigned = len(self.ids)
            data.ids[:data.copied] = self.ids[:data.copied]
        elif kind == 1:
            data.total, data.active, data.terminated = self.total, self.active, self.terminated
        elif kind == 9:
            data.memory[2:] = self.process, self.job
        else:
            raise AssertionError(kind)
        return self.query_ok

    def K32GetProcessMemoryInfo(self, handle, ptr, size):
        pair = self.memory[handle.value - 2**33]
        if pair is None:
            return False
        ptr._obj.rss, ptr._obj.peak = pair
        return True

    def WaitForSingleObject(self, handle, timeout):
        return self.wait

    def CloseHandle(self, handle):
        self.closed.append(handle.value - 2**33)
        return True


class Reader(unittest.TestCase):
    def new(self):
        self.k = FakeKernel()
        with patch.object(hp.c, "WinDLL", create=True, return_value=self.k):
            self.m = hp.HostPeaks()
        self.addCleanup(self.m.close)
        self.m.bind(123, 1, guard.JobLimits)

    def test_disjoint_peaks(self):
        with patch.object(hp, "time", SimpleNamespace(monotonic_ns=Mock(
                side_effect=[100, 102, 105, 110, 115, 121]))):
            self.new()
            self.m.sample(16)
            self.k.memory = {1: (12, 13), 2: (13, 26)}
            self.m.sample(31)
            self.k.wait = 0
            self.k.memory = {1: (0, 19), 2: (0, 33)}
            self.m.finish()
            with self.assertRaises(RuntimeError):
                self.m.report()
            self.m.close()
        self.assertEqual(self.k.closed, [2, 1])
        self.assertEqual(self.k.OpenProcess.call_count, 2)
        self.assertEqual(self.m.report(), dict(
            schema=1, samples=2, members=2, active_at_end=0, skipped_sweeps=0,
            guard_sum_rss_bytes=31, guard_sum_at_ns=10, sample_sum_rss_bytes=27,
            sample_sum_at_ns=5, sample_max_rss_bytes=20, sample_max_at_ns=5,
            root_peak_working_set_bytes=19, max_member_peak_working_set_bytes=33,
            peak_process_commit_bytes=40, peak_job_commit_bytes=63,
            final_read_ns=21, max_sample_gap_ns=10))

    def test_reject_bad_sweeps(self):
        for key, value in [("ids", [1, 1]), ("ids", list(range(1, 66))), ("member", False),
                           ("wait", -1), ("query_ok", False), ("memory", {1: (8, 7)}),
                           ("memory", {1: None})]:
            with self.subTest(key=key):
                self.new()
                setattr(self.k, key, value)
                with self.assertRaises(RuntimeError):
                    self.m.sample(29)
                self.m.close()
                with self.assertRaises(RuntimeError):
                    self.m.report()
                if key == "member":
                    self.assertEqual(self.k.closed, [2, 1])

    def test_disappeared_before_open(self):
        self.new()
        self.k.OpenProcess.side_effect = None
        self.k.OpenProcess.return_value = 0
        with self.assertRaises(RuntimeError):
            self.m.sample(30)
        self.m.close()
        self.assertEqual(self.k.closed, [1])

    def test_incomplete_final_accounting(self):
        for key, value in [("total", 3), ("active", 1), ("terminated", 1), ("wait", 258),
                           ("process", 0), ("job", 3), ("memory", {1: None}),
                           ("memory", {1: (0, 9)})]:
            with self.subTest(key=key):
                self.new()
                self.m.sample(29)
                self.k.wait = 0
                setattr(self.k, key, value)
                with self.assertRaises(RuntimeError):
                    self.m.finish()
                self.m.close()
                with self.assertRaises(RuntimeError):
                    self.m.report()

    def test_torn_pass_and_recycled_number(self):
        self.new()
        self.m.sample(29)
        self.k.wait = 0
        self.k.total = 3
        self.m.sample(11)
        self.assertEqual((self.m.skipped, self.m.samples), (1, 1))
        self.assertEqual(self.k.OpenProcess.call_count, 2)
        with self.assertRaisesRegex(RuntimeError, "unobserved"):
            self.m.finish()

    def test_all_closes_attempted(self):
        self.new()
        self.m.sample(29)
        self.k.CloseHandle = Mock(side_effect=[False, True])
        with self.assertRaises(RuntimeError):
            self.m.close()
        self.assertEqual(self.k.CloseHandle.call_count, 2)


class Interface(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.source, self.out = self.root / "empty source", self.root / "output"
        self.source.mkdir()
        self.boundary = Mock(return_value=0)
        self.observer = Mock()
        self.observer.report.return_value = {"fixture": 1}
        self.enterContext(patch.object(hp, "HostPeaks", return_value=self.observer))
        self.enterContext(patch.object(guard, "supervise", self.boundary))
        self.audit = Mock(return_value=dict(active=1, calls=1, chunk_files=1, encoded_bytes=1))
        self.enterContext(patch.multiple(run, ROOT=self.root/"checkout", audit=self.audit,
            validate_source=Mock(), check_software=Mock(), resources=Mock()))
        self.args = ["--input", str(self.source), "--out", str(self.out), "--expect-sha256", "ab"*32]
        self.marker = self.out / "INCOMPLETE"

    def call(self, args, stream=None):
        self.stream = stream or StringIO()
        with redirect_stdout(self.stream), redirect_stderr(StringIO()):
            return run.main(args + self.args)

    def test_invalid_before_dispatch(self):
        for args in [["--host-peaks"], ["--check", "--host-peaks"],
                     ["--run", "S", "--host-peaks", "--host-peaks"],
                     ["--run", "C", "--host-peaks=1"], ["--run", "S", "--host-p"]]:
            with self.assertRaises(SystemExit) as caught:
                self.call(args)
            self.assertEqual(caught.exception.code, 2)
        self.boundary.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_opt_in_has_one_extra_key(self):
        self.assertEqual(self.call(["--run", "C", "--host-peaks"]), 0)
        cmd, dest, limit = self.boundary.call_args.args
        self.assertEqual((dest, limit), (self.out, 5400))
        self.assertNotIn("--host-peaks", cmd)
        self.assertEqual(self.boundary.call_args.kwargs, {"peaks": self.observer})
        self.assertEqual(json.loads(self.stream.getvalue()), dict(
            mode="C", status="ok", counters=self.audit.return_value, host_peaks={"fixture": 1}))
        self.assertEqual(list(self.out.iterdir()), [])

    def test_missing_helper_only_blocks_measured_launch(self):
        with patch.object(run, "HERE", self.root), patch.dict(sys.modules, host_peaks=None):
            self.assertEqual(self.call(["--run", "S", "--host-peaks"]), 1)
            self.boundary.assert_not_called()
            self.assertFalse(self.out.exists())
            self.assertEqual(self.call(["--check"]), 0)
            self.assertEqual(json.loads(self.stream.getvalue()),
                             dict(mode="check", status="ok", gpu_checked=False))
            self.assertEqual(self.call(["--run", "S"]), 0)
            self.assertNotIn("host_peaks", json.loads(self.stream.getvalue()))
            self.assertEqual(self.boundary.call_args.kwargs, {})

    def test_refused_meter(self):
        self.observer.report.side_effect = RuntimeError("missing terminal measurement")
        self.assertEqual(self.call(["--run", "S", "--host-peaks"]), 1)
        self.assertTrue(self.marker.is_file())
        self.assertEqual(self.stream.getvalue(), "")

    def test_failed_flush_is_incomplete(self):
        class Blocked(StringIO):
            def flush(self):
                raise BrokenPipeError()
        self.assertEqual(self.call(["--run", "C", "--host-peaks"], Blocked()), 1)
        self.assertTrue(self.marker.is_file())

    def test_unlink_failure_after_print(self):
        with patch.object(Path, "unlink", side_effect=PermissionError()):
            code = self.call(["--run", "S", "--host-peaks"])
        self.assertEqual(code, 1)
        self.assertTrue(self.marker.is_file())
        self.assertEqual(json.loads(self.stream.getvalue())["status"], "ok")

    def test_elapsed_time_counts(self):
        child = Mock(returncode=0)
        child.poll.return_value = 0
        child.memory_info.return_value.rss = 8
        child.children.return_value = []
        clock = Mock(monotonic=Mock(side_effect=[3, 5]))
        with patch.multiple(guard, headroom=Mock(return_value=1), time=clock), \
             patch.dict(sys.modules, {"psutil": SimpleNamespace(NoSuchProcess=ProcessLookupError)}):
            with self.assertRaisesRegex(RuntimeError, "time limit"):
                guard.monitor(child, {child}, 4, Mock(), self.root, 1, peaks=self.observer)
        self.observer.sample.assert_called_once_with(8)
        self.observer.finish.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
