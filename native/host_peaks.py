"""Optional x64 Windows counters for the worker's private Job. No worker changes."""
from contextlib import ExitStack
import ctypes as c
import time


class _Pids(c.Structure):
    _fields_ = [("assigned", c.c_uint32), ("copied", c.c_uint32), ("ids", c.c_size_t * 64)]


class _Counts(c.Structure):
    _fields_ = [("times", c.c_uint64 * 4), ("faults", c.c_uint32), ("total", c.c_uint32),
                ("active", c.c_uint32), ("terminated", c.c_uint32)]


class _Memory(c.Structure):
    _fields_ = [("cb", c.c_uint32), ("faults", c.c_uint32), ("peak", c.c_size_t),
                ("rss", c.c_size_t), ("other", c.c_size_t * 6)]


def _need(ok, reason):
    if not ok:
        raise RuntimeError("Host peaks unavailable: " + reason)


class HostPeaks:
    """One run. Borrow the Job handle and retain only verified process handles."""

    def __init__(self):
        self.api = c.WinDLL("kernel32", use_last_error=True)
        self.api.OpenProcess.restype = c.c_void_p
        self.handles, self.high = {}, {}
        self.closers = ExitStack()
        self.samples = self.skipped = self.sum_rss = self.max_rss = 0
        self.guard_sum = self.last = self.gap = 0
        self.closed = False
        self.result = None

    def bind(self, job, pid, limits):
        _need((c.sizeof(_Memory), c.sizeof(_Counts), c.sizeof(limits)) == (72, 48, 144),
              "unexpected Windows ABI")
        self.job, self.root, self.limits = job, pid, limits
        self._pin(pid)
        self.start = time.monotonic_ns()  # just before resume

    def _query(self, kind, data):
        size = c.c_uint32()
        _need(self.api.QueryInformationJobObject(self.job, kind, c.byref(data), c.sizeof(data),
                                                 c.byref(size)), "job query")
        if kind == 3:
            _need(data.assigned == data.copied <= len(data.ids)
                  and 8 + 8 * data.copied <= size.value <= c.sizeof(data), "partial member list")
        else:
            _need(size.value == c.sizeof(data), "short job query")
        return data

    def _release(self, handle):
        _need(self.api.CloseHandle(handle), "process handle close")

    def _pin(self, pid):
        if pid not in self.handles:
            _need(0 < pid <= 0xffffffff and len(self.handles) < 64, "member limit or PID")
            # SYNCHRONIZE | PROCESS_QUERY_INFORMATION. Never read process contents.
            h = c.c_void_p(self.api.OpenProcess(0x100400, False, c.c_uint32(pid)))
            _need(h.value, "cannot open member")
            self.closers.callback(self._release, h)
            inside = c.c_int()
            _need(self.api.IsProcessInJob(h, self.job, c.byref(inside)) and inside.value,
                  "unverified job membership")
            self.handles[pid] = h
        return self.handles[pid]

    def _memory(self, handle):
        m = _Memory(cb=c.sizeof(_Memory))
        _need(self.api.K32GetProcessMemoryInfo(handle, c.byref(m), m.cb), "process counters")
        _need(m.cb == c.sizeof(m) and m.peak and m.peak >= m.rss, "invalid working set")
        return m

    def _exited(self, handle):
        status = self.api.WaitForSingleObject(handle, 0)
        _need(status in (0, 258), "member wait")
        return status == 0

    def sample(self, guard_rss):
        # Keep the actual psutil guard value separate from the private Job sweep.
        if guard_rss > self.guard_sum:
            self.guard_sum, self.guard_at = guard_rss, time.monotonic_ns() - self.start
        members = self._query(3, _Pids())
        ids = members.ids[:members.copied]
        if not ids:
            return
        _need(len(set(ids)) == len(ids), "duplicate member")
        rows = {}
        for pid in ids:
            h = self._pin(pid)
            if self._exited(h):
                self.skipped += 1
                return
            rows[pid] = self._memory(h)
        if any(self._exited(self.handles[p]) for p in ids):
            self.skipped += 1
            return
        # A sweep is sequential. Its end time is not the time of a physical peak.
        now = time.monotonic_ns() - self.start
        self.gap, self.last = max(self.gap, now - self.last), now
        for pid, row in rows.items():
            self.high[pid] = max(self.high.get(pid, 0), row.peak)
        current = [row.rss for row in rows.values()]
        if sum(current) > self.sum_rss:
            self.sum_rss, self.sum_at = sum(current), now
        if max(current) > self.max_rss:
            self.max_rss, self.max_at = max(current), now
        self.samples += 1

    def finish(self):
        counts = self._query(1, _Counts())
        _need(counts.active == counts.terminated == 0, "active or limit-terminated member")
        _need(counts.total == len(self.handles) == len(self.high), "unobserved member")
        _need(self.samples and self.sum_rss and self.max_rss and self.guard_sum, "no live samples")
        for pid, h in self.handles.items():
            _need(self._exited(h), "member still running")
            peak = self._memory(h).peak
            _need(peak >= self.high[pid], "terminal peak regressed")
            self.high[pid] = peak
        process, job = self._query(9, self.limits()).memory[2:]
        _need(0 < process <= job, "invalid committed memory")
        end = time.monotonic_ns() - self.start
        self.result = dict(
            schema=1, members=counts.total, active_at_end=counts.active, samples=self.samples,
            guard_sum_rss_bytes=self.guard_sum, guard_sum_at_ns=self.guard_at,
            skipped_sweeps=self.skipped, sample_sum_rss_bytes=self.sum_rss,
            sample_sum_at_ns=self.sum_at, sample_max_rss_bytes=self.max_rss,
            sample_max_at_ns=self.max_at, root_peak_working_set_bytes=self.high[self.root],
            max_member_peak_working_set_bytes=max(self.high.values()),
            peak_process_commit_bytes=process, peak_job_commit_bytes=job,
            max_sample_gap_ns=max(self.gap, end - self.last), final_read_ns=end)

    def close(self):
        self.closers.close()
        self.closed = True

    def report(self):
        _need(self.closed and self.result is not None, "no closed terminal record")
        return self.result
