"""Worker supervision tests. No child, host setting, GPU or disk probe is used."""
from contextlib import nullcontext
from io import StringIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import job_guard as guard

class TestJobGuard(unittest.TestCase):
    def setUp(self):
        self.dest = Path(self.enterContext(TemporaryDirectory()))
        self.cmd = ["fake interpreter", "a & b.py", "C"]
        self.err, self.allowed = StringIO(), [1, 4, 7, 9]
        self.parent = Mock(cpu_affinity=Mock(return_value=self.allowed.copy()))
        self.child = self.process(2)
        self.child.poll.return_value = self.child.returncode = 0
        self.ps = SimpleNamespace(Process=Mock(return_value=self.parent), Popen=Mock(return_value=self.child),
                                  NoSuchProcess=type("Gone", (Exception,), {}),
                                  wait_procs=Mock(return_value=([], [])))
        self.enterContext(patch.dict(sys.modules, {"psutil": self.ps}))
        self.clock = Mock(monotonic=Mock(return_value=120.))
        self.gpu, self.space = Mock(return_value=16 * guard.GIB), Mock(return_value=80 * guard.GIB)
        self.attach = Mock(return_value=None)
        self.enterContext(patch.multiple(guard, create=True, time=self.clock, mains=Mock(return_value=True),
            sys=SimpleNamespace(stderr=self.err), lifetime=Mock(return_value=nullcontext(self.attach)),
            os=SimpleNamespace(environ={}), board=Mock(return_value=nullcontext(self.gpu)),
            headroom=self.space, subprocess=SimpleNamespace(DEVNULL=-3, CREATE_NEW_PROCESS_GROUP=512, CREATE_SUSPENDED=4)))

    @staticmethod
    def process(gib):
        return Mock(children=Mock(return_value=[]), is_running=Mock(return_value=False),
                    memory_info=Mock(return_value=SimpleNamespace(rss=gib * guard.GIB)))

    def launch(self):
        return guard.supervise(self.cmd, self.dest, 7)

    def cleanup_checked(self, *others):
        self.assertEqual(self.parent.cpu_affinity.call_args_list,
                         [call(), call(self.allowed[:3]), call(self.allowed)])
        self.ps.wait_procs.assert_called_once()
        wait = self.ps.wait_procs.call_args
        self.assertEqual(set(wait.args[0]), {self.child, *others})
        self.assertEqual(wait.kwargs, {"timeout": 5})

    def test_exact_invocation_deadline_and_progress(self):
        self.child.poll.side_effect = [None, 0]
        self.clock.monotonic.side_effect = [120., 126., 127.]
        self.assertEqual(self.launch(), 0)
        self.ps.Popen.assert_called_once()
        args, kw = self.ps.Popen.call_args
        self.assertEqual(args, (self.cmd,))
        self.attach.assert_called_once_with(self.child)
        env = kw["env"]
        self.assertEqual(kw, dict(cwd=self.dest, shell=False, stdin=-3, stdout=self.err,
                                  stderr=self.err, env=env, creationflags=516))
        for key in ("TEMP", "TMP", "TMPDIR"):
            self.assertEqual(env[key], str(self.dest / "tmp"))
        self.assertEqual(self.space.call_args_list, [call(self.dest, True), call(self.dest), call(self.dest)])
        self.assertEqual(self.gpu.call_count, 2)
        self.clock.sleep.assert_called_once_with(.2)
        self.cleanup_checked()

    def test_nonzero_is_returned(self):
        self.child.poll.return_value = self.child.returncode = 23
        self.assertEqual(self.launch(), 23)
        self.cleanup_checked()

    def test_low_ram_before_launch(self):
        self.space.side_effect = lambda path, start: guard.check_host(31*guard.GIB, 80*guard.GIB, start)
        with self.assertRaisesRegex(RuntimeError, "physical RAM"):
            self.launch()
        self.ps.Popen.assert_not_called()

    def test_tree_rss(self):
        other = self.process(10)
        self.child.children.return_value = [other]
        with self.assertRaisesRegex(RuntimeError, "RSS"):
            self.launch()
        self.child.kill.assert_called()
        other.kill.assert_called()
        self.cleanup_checked(other)

    def test_leftover_descendant(self):
        other = self.process(1)
        other.is_running.return_value = True
        self.child.children.return_value = [other]
        with self.assertRaisesRegex(RuntimeError, "active descendant"):
            self.launch()
        self.cleanup_checked(other)

    def test_attach_failure(self):
        self.attach.side_effect = RuntimeError("simulated attachment failure")
        with self.assertRaisesRegex(RuntimeError, "attachment failure"):
            self.launch()
        self.cleanup_checked()

    def test_timeout(self):
        self.clock.monotonic.side_effect = [120., 127.001]
        with self.assertRaisesRegex(RuntimeError, "time limit"):
            self.launch()
        self.child.kill.assert_called()
        self.cleanup_checked()

    def test_interrupt_finds_late_descendant(self):
        late = self.process(1)
        late.is_running.return_value = True
        self.child.children.side_effect = [[], [late]]
        self.child.poll.return_value = None
        self.clock.sleep.side_effect = KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            self.launch()
        self.child.kill.assert_called()
        late.kill.assert_called()
        self.cleanup_checked(late)


if __name__ == "__main__":
    unittest.main()
