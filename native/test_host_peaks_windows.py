"""One isolated Windows exercise. Explicit --generated or --terminal only. No application or GPU."""
from contextlib import contextmanager, nullcontext
import ctypes as c
from functools import wraps
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
M = 1 << 20
# Fixed code and no shell command. Report only this synthetic process's counters.
CHILD = r"""
import ctypes as c, gc, json, os, psutil, time
p = psutil.Process()
assert len(p.cpu_affinity()) == 1 and p.nice() == psutil.BELOW_NORMAL_PRIORITY_CLASS
assert os.environ["CUDA_VISIBLE_DEVICES"] == "-1"
k = c.WinDLL("kernel32", use_last_error=True)
k.GetCurrentProcess.restype = c.c_void_p
me = c.c_void_p(k.GetCurrentProcess())
def measure():
    info = p.memory_info()._asdict()
    buf = (c.c_uint64*9)()
    buf[0] = c.sizeof(buf)
    assert k.K32GetProcessMemoryInfo(me, c.byref(buf), c.sizeof(buf))
    high = {key:info[key] for key in ("peak_rss","peak_wset","peak_working_set_size") if key in info}
    return dict(rss=info["rss"], os_rss=buf[2], os_peak=buf[1], psutil_high=high,
                cpu=p.cpu_affinity())
before = measure()
if pulse:
    with open("ready", "x"):
        pass
    deadline = time.monotonic() + 3
    while not os.path.exists("go"):
        assert time.monotonic() < deadline
        time.sleep(0.005)
data = bytearray(16 << 20)
for i in range(0, len(data), 4096):
    data[i] = 73
held = measure()
if not pulse:
    time.sleep(0.65)
del data
gc.collect()
released = measure()
with open("own.json","x",encoding="ascii") as f:
    json.dump([before,held,released], f)
if not pulse:
    time.sleep(0.24)
"""


def need(test, reason):
    if not test:
        raise AssertionError(reason)


@contextmanager
def capsule(guard, psutil, dest, expected, record, control):
    """Wrap the disposable child in an additional independent 256 MiB job."""
    k = c.WinDLL("kernel32", use_last_error=True)
    k.CreateJobObjectW.restype = k.OpenProcess.restype = c.c_void_p
    j = c.c_void_p(k.CreateJobObjectW(None, None))
    need(j.value, "cannot create test job")
    spawn = psutil.Popen
    started = []
    try:
        limits = guard.JobLimits(flags=0x2208, active=6)  # kill on close, job memory, process count
        limits.memory[1] = 256 * M
        need(k.SetInformationJobObject(j, 9, c.byref(limits), c.sizeof(limits)), "cap failed")

        def launch(cmd, **kw):
            need(cmd == expected and not started and kw["cwd"] == dest
                 and kw["shell"] is False and kw["creationflags"] == 516, "unexpected command")
            system = os.environ["SystemRoot"]
            kw["env"] = dict(SystemRoot=system, WINDIR=system, PATH=system + r"\System32",
                             TEMP=str(dest), TMP=str(dest), TMPDIR=str(dest), CUDA_VISIBLE_DEVICES="-1",
                             PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1", OMP_NUM_THREADS="1",
                             MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
            child = spawn(cmd, **kw)
            started.append(child)
            try:
                h = c.c_void_p(k.OpenProcess(0x101, False, child.pid))
                need(h.value, "test process not available")
                try:
                    need(k.AssignProcessToJobObject(j, h), "outer job assignment")
                finally:
                    k.CloseHandle(h)
            except BaseException:
                child.kill()
                child.wait(3)
                raise
            return child

        def headroom(path, start=False):
            need(psutil.virtual_memory().available > 20 * guard.GIB, "insufficient headroom")
            return 80 * guard.GIB

        ready = 0
        def after_guard():
            nonlocal ready
            if control is not None and (dest/"ready").is_file():
                ready += 1
                if ready == 2:  # signal only after a full pass while the interpreter is ready
                    (dest/"go").touch(exist_ok=False)

        read = psutil.Process.memory_info
        @wraps(read)
        def observe(process):
            info = read(process)  # same call and return value as the ordinary guard
            if process.pid != os.getpid():
                peak = getattr(info, "peak_wset", getattr(info, "peak_rss", None))
                if peak is not None:
                    control[process.pid] = max(control.get(process.pid, 0), peak)
            return info

        relay = (nullcontext() if control is None else
                 patch.object(psutil.Process, "memory_info", observe))
        with relay, patch.object(psutil, "Popen", launch), patch.multiple(
                guard, board=lambda: nullcontext(after_guard), mains=lambda: True, headroom=headroom):
            yield
    finally:
        try:
            values = (c.c_uint32 * 12)()
            end = time.monotonic() + 3
            while True:
                need(k.QueryInformationJobObject(j, 1, c.byref(values), 48, None), "outer count")
                if values[10] == 0 or time.monotonic() >= end:
                    break
                time.sleep(0.02)
            counters = guard.JobLimits()
            need(k.QueryInformationJobObject(j, 9, c.byref(counters), c.sizeof(counters), None),
                 "outer limits")
            record.update(active=values[10], total=values[9], limit_terminated=values[11],
                          child_commit=counters.memory[3], starts=len(started))
            need(values[10] == 0 and not values[11], "unclean outer closure")
            need(0 < counters.memory[3] <= 256*M and len(started) == 1, "outer budget")
        finally:
            need(k.CloseHandle(j), "outer job handle")


def exercise(guard, peaks, psutil, name):
    result = dict(case=name)
    expected_code = 23 if name == "nonzero" else 0
    pulse = name == "terminal"
    control = {} if pulse else None
    code = "pulse = %r\n" % pulse + CHILD + "\nraise SystemExit(%d)" % expected_code
    cmd = [sys.executable, "-I", "-B", "-c", code]
    observer = peaks.HostPeaks() if name != "default" else None
    options = {} if observer is None else {"peaks": observer}
    if name == "interrupted":
        original = observer.sample
        def interrupt(rss):
            original(rss)
            if observer.samples >= 2:
                raise RuntimeError("injected observation failure")
        observer.sample = interrupt
    try:
        allowed = psutil.Process().cpu_affinity()
        with TemporaryDirectory() as t:
            dest = Path(t)
            with capsule(guard, psutil, dest, cmd.copy(), result, control):
                try:
                    code = guard.supervise(cmd, dest, 7, **options)
                except RuntimeError as exc:
                    if name != "interrupted" or str(exc) != "injected observation failure":
                        raise
                    result["injected_failure_caught"] = True
                else:
                    need(name != "interrupted" and code == expected_code, "wrong exit code")
                    result["child_exit"] = code
            need(psutil.Process().cpu_affinity() == allowed, "affinity restoration")
            if name != "interrupted":
                before, held, released = json.loads((dest/"own.json").read_text(encoding="ascii"))
                result["child"] = [before, held, released]
                need(held["os_rss"] - before["os_rss"] >= 12*M, "hold not resident")
                need(released["os_rss"] < held["os_rss"] - 8*M, "release not observed")
                for info in result["child"]:
                    need(info["cpu"] == allowed, "child affinity changed")
                    need(abs(info["rss"]-info["os_rss"]) < 2*M, "psutil working set mismatch")
                    for reported in info["psutil_high"].values():
                        need(abs(reported-info["os_peak"]) < 2*M, "psutil OS peak mismatch")
            if name == "measured" or pulse:
                r = observer.report()
                result["host_peaks"] = r
                need(r["members"] == result["total"] and r["active_at_end"] == 0, "identity count")
                need(r["max_member_peak_working_set_bytes"] >= released["os_peak"], "lost OS peak")
                if pulse:
                    complete = set(control) == set(observer.handles)
                    high = max(control.values()) if complete else None
                    result["terminal_control"] = dict(all_identities=complete, polled_peak_bytes=high,
                        captured_extra=complete and
                        held["os_peak"] - max(high, r["sample_max_rss_bytes"]) >= 8*M)
                else:
                    need(r["sample_sum_rss_bytes"] >= r["sample_max_rss_bytes"] >= held["os_rss"]-2*M,
                         "missed held memory")
                    need(r["guard_sum_rss_bytes"] >= held["os_rss"]-2*M, "missing guard RSS")
                if not pulse and r["members"] > 1:
                    need(r["sample_sum_rss_bytes"] > r["sample_max_rss_bytes"] and
                         r["guard_sum_rss_bytes"] > r["sample_max_rss_bytes"],
                         "no evidence of sustained contributions from multiple processes")
                need(r["samples"] >= (2 if pulse else 3) and all(0 <= r[k] <= r["final_read_ns"] for k in
                     ("sample_sum_at_ns", "sample_max_at_ns", "guard_sum_at_ns",
                      "max_sample_gap_ns")), "invalid sample times")
            elif observer is not None:
                need(observer.result is None, "unexpected partial receipt")
            result["pass"] = True
    finally:
        print(json.dumps(result, sort_keys=True), flush=True)


def main():
    need(sys.argv[1:] in (["--generated"], ["--terminal"]) and __debug__ and sys.flags.isolated
         and sys.dont_write_bytecode and sys.platform == "win32" and sys.maxsize > 2**32,
         "Use 64-bit Windows Python -I -B with --generated or --terminal")
    sys.path.insert(0, str(HERE))
    import job_guard
    import host_peaks
    import psutil
    proc = psutil.Process()
    need(len(proc.cpu_affinity()) == 1 and proc.nice() == psutil.BELOW_NORMAL_PRIORITY_CLASS,
         "Test requires one inherited CPU below normal")
    need(psutil.virtual_memory().available > 20 * job_guard.GIB, "insufficient headroom")
    print(json.dumps(dict(python=sys.version.split()[0], psutil=psutil.__version__,
                          cpu=proc.cpu_affinity(), below_normal=True)), flush=True)
    cases = ("terminal",) if sys.argv[1] == "--terminal" else (
        "measured", "default", "nonzero", "interrupted")
    for name in cases:
        exercise(job_guard, host_peaks, psutil, name)
    final = proc.memory_info()._asdict()
    print(json.dumps(dict(controller={k: final[k] for k in ("rss", "peak_wset", "peak_pagefile")
                                      if k in final}, passed=len(cases))), flush=True)


if __name__ == "__main__":
    main()
