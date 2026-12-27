"""Offline checks and supervision for a single explicit Windows CUDA invocation."""
from contextlib import contextmanager
import ctypes as c
import os
import shutil
import subprocess
import sys
import time

GIB = 1 << 30


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def check_host(available, free, start=False):
    check(available >= (32 if start else 22) * GIB, "Insufficient available physical RAM")
    check(free >= (62 if start else 40) * GIB, "Insufficient space on the job volume")


def headroom(path, start=False):
    import psutil
    free = shutil.disk_usage(path).free
    check_host(psutil.virtual_memory().available, free, start)
    return free


def preflight(parent, launch):
    check(os.name == "nt", "This guarded worker requires Windows x64")
    kernel = c.windll.kernel32
    drive = c.c_wchar_p(parent.anchor)
    check(kernel.GetDriveTypeW(drive) == 3, "Use a fixed local output volume")
    units, size = c.c_ulong(), c.c_ulong()
    check(kernel.GetDiskFreeSpaceW(drive, c.byref(units), c.byref(size),
                                   c.byref(c.c_ulong()), c.byref(c.c_ulong()))
          and units.value * size.value == 4096, "Expected 4 KiB allocation units")
    headroom(parent, True)
    if launch:
        check(mains(), "Start on mains power")


def mains():
    power = (c.c_ubyte * 12)()
    return bool(c.windll.kernel32.GetSystemPowerStatus(power) and power[0] == 1)


class Memory(c.Structure):
    _fields_ = [(name, c.c_ulonglong) for name in ("total", "free", "used")]


@contextmanager
def board():
    """NVML from the system driver. Refuse ambiguous multi-GPU mapping."""
    check(os.environ.get("CUDA_VISIBLE_DEVICES", "0") == "0", "Expected visible device 0")
    api = c.WinDLL("nvml.dll", winmode=0x800)  # system32 only
    def call(fn, *args):
        check(fn(*args) == 0, "NVIDIA memory or device check failed")
    call(api.nvmlInit_v2)
    try:
        count, device = c.c_uint(), c.c_void_p()
        call(api.nvmlDeviceGetCount_v2, c.byref(count))
        check(count.value == 1, "Use a single NVIDIA board")
        call(api.nvmlDeviceGetHandleByIndex_v2, 0, c.byref(device))
        major, minor = c.c_int(), c.c_int()
        call(api.nvmlDeviceGetCudaComputeCapability, device, c.byref(major), c.byref(minor))
        check(major.value >= 8, "Use a native BF16 GPU")
        def sample():
            mem = Memory()
            call(api.nvmlDeviceGetMemoryInfo, device, c.byref(mem))
            check(0 < mem.free <= mem.total < 1024*GIB and mem.used <= min(mem.total,12*GIB),
                  "Invalid or excessive board allocation")
            return mem.free
        check(sample() >= 12 * GIB, "Need 12 GiB free VRAM")
        yield sample
    finally:
        call(api.nvmlShutdown)


def child_environment(tmp):
    env = os.environ.copy()
    env.update(TEMP=str(tmp), TMP=str(tmp), TMPDIR=str(tmp), CUDA_VISIBLE_DEVICES="0",
               CUDA_CACHE_PATH=str(tmp/"cuda"), CUDA_MODULE_LOADING="LAZY",
               TORCH_HOME=str(tmp/"torch"), TORCHINDUCTOR_CACHE_DIR=str(tmp/"inductor"),
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               NUMEXPR_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1")
    return env


class JobLimits(c.Structure):
    # JOBOBJECT_EXTENDED_LIMIT_INFORMATION on Windows x64
    _fields_ = [("times", c.c_int64*2), ("flags", c.c_uint32), ("working_set", c.c_size_t*2),
                ("active", c.c_uint32), ("affinity", c.c_size_t), ("priorities", c.c_uint32*2),
                ("io", c.c_uint64*6), ("memory", c.c_size_t*4)]


@contextmanager
def lifetime(*, peaks=None):
    """Attach before resuming. A noninherited job handle contains the venv's child too."""
    api = c.WinDLL("kernel32", use_last_error=True)
    api.CreateJobObjectW.restype = api.OpenProcess.restype = c.c_void_p
    handle = c.c_void_p(api.CreateJobObjectW(None, None))
    check(handle.value, "Cannot create a private job object")
    try:
        limits = JobLimits(flags=0x2000)  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        check(api.SetInformationJobObject(handle, 9, c.byref(limits), c.sizeof(limits)),
              "Cannot set job lifetime")
        def attach(p):
            process = c.c_void_p(api.OpenProcess(0x101, False, p.pid))
            check(process.value, "Cannot open suspended worker")
            try:
                check(api.AssignProcessToJobObject(handle, process), "Cannot contain worker")
            finally:
                api.CloseHandle(process)
            if peaks is not None:
                peaks.bind(handle, p.pid, JobLimits)
            p.resume()
        yield attach
    finally:
        try:
            check(api.CloseHandle(handle), "Cannot close job handle")
        finally:
            if peaks is not None:
                peaks.close()


def supervise(cmd, dest, timeout, *, peaks=None):
    import psutil
    tmp = dest / "tmp"
    tmp.mkdir()
    with board() as gpu:
        start_free = headroom(dest, True)
        deadline = time.monotonic() + timeout
        # Inherit only the first three permitted cores unless already more restricted.
        proc = psutil.Process()
        permitted = proc.cpu_affinity()
        active = set()
        try:
            proc.cpu_affinity(permitted[:3])
            options = {} if peaks is None else {"peaks": peaks}
            with lifetime(**options) as attach:
                check(mains(), "Start on mains power")
                child = psutil.Popen(cmd, cwd=dest, env=child_environment(tmp), shell=False,
                                     stdin=subprocess.DEVNULL, stdout=sys.stderr, stderr=sys.stderr,
                                     creationflags=subprocess.CREATE_NEW_PROCESS_GROUP | 4)  # suspended
                active.add(child)
                attach(child)
                return monitor(child, active, deadline, gpu, dest, start_free, **options)
        finally:
            try:
                cleanup(psutil, active)
            finally:
                proc.cpu_affinity(permitted)


def monitor(child, active, deadline, gpu, dest, start_free, *, peaks=None):
    import psutil
    while True:
        for p in tuple(active):
            try:
                active.update(p.children(recursive=True))
            except psutil.NoSuchProcess:
                active.discard(p)
        rss = 0
        for p in tuple(active):
            try:
                rss += p.memory_info().rss
            except psutil.NoSuchProcess:
                active.discard(p)
        check(rss <= 23 * GIB // 2, "Worker tree exceeded 11.5 GiB RSS")
        check(start_free - headroom(dest) <= 22 * GIB, "Job disk allowance exceeded")
        if peaks is not None:
            peaks.sample(rss)
        gpu()
        check(time.monotonic() <= deadline, "Worker reached the time limit")
        if child.poll() is not None:
            check(not any(p != child and p.is_running() for p in active),
                  "Worker left an active descendant")
            if peaks is not None and child.returncode == 0:
                peaks.finish()
                check(time.monotonic() <= deadline, "Host measurement reached the time limit")
            return child.returncode
        time.sleep(0.2)


def cleanup(psutil, active):
    for p in tuple(active):
        try:
            active.update(p.children(recursive=True))
            p.kill()
        except psutil.NoSuchProcess:
            pass
    for p in active:
        try:
            if p.is_running():
                p.kill()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(list(active), timeout=5)
    check(not alive, "Could not stop the entire private worker tree")
