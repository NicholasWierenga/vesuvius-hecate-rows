"""Sample a fresh benchmark process and its descendants. No changes to parent settings."""

import os
import subprocess
import time
from pathlib import Path

import psutil

_PERIOD = 0.15
_TREE_LIMIT = 23 * 2**29  # 11.5 GiB simultaneous RSS


def _size(root):
    """Logical file lengths, including mapped files, without following links."""
    size = 0
    try:
        with os.scandir(root) as files:
            for item in files:
                try:
                    if item.is_file(follow_symlinks=False):
                        size += item.stat(follow_symlinks=False).st_size
                    elif item.is_dir(follow_symlinks=False) and not os.path.isjunction(item.path):
                        size += _size(item.path)
                except FileNotFoundError:
                    pass  # the child may already have unlinked a temporary file
    except FileNotFoundError:
        pass
    return size


def measure(cmd: list, cwd: Path, temp: Path, log: Path, env: dict, timeout: int = 1200):
    """Return JSON-safe wall time, peak bytes and process I/O for one process tree.

    Tree RSS sums simultaneous samples and can double-count shared pages. Single
    process peaks use the OS working-set high water mark where available. I/O
    sums last observed counters, not physical disk traffic. Short-lived files
    and processes can escape sampling. Keep the log and output outside temp.
    """
    temp = Path(temp).resolve()
    temp.mkdir(parents=True, exist_ok=True)
    if any(temp.iterdir()) or Path(log).resolve().is_relative_to(temp):
        raise ValueError("Use empty scratch and a separate log")
    child_env = dict(env, TEMP=str(temp), TMP=str(temp), TMPDIR=str(temp))
    peak_single = peak_tree = scratch = 0
    counters = {}
    stopped = None
    with Path(log).open("wb") as stream:
        start = time.monotonic()
        child = psutil.Popen(cmd, cwd=cwd, env=child_env, stdout=stream, stderr=subprocess.STDOUT)
        active = {child}
        while True:
            tick = time.monotonic()
            rss = 0
            for process in tuple(active):
                try:
                    if not process.is_running() or process.status() == psutil.STATUS_ZOMBIE:
                        active.discard(process)
                        continue
                    active.update(process.children())
                except psutil.NoSuchProcess:
                    active.discard(process)
            for process in active:
                try:
                    mem = process.memory_info()
                    rss += mem.rss
                    peak_single = max(peak_single, getattr(mem, "peak_wset", mem.rss))
                    counters.setdefault(process, (0, 0))
                    io = process.io_counters()
                    counters[process] = (io.read_bytes, io.write_bytes)
                except (psutil.NoSuchProcess, psutil.AccessDenied, AttributeError):
                    pass
            peak_tree = max(peak_tree, rss)
            scratch = max(scratch, _size(temp))
            remaining = timeout - (time.monotonic() - start)
            if child.poll() is not None and not active:
                break
            if rss > _TREE_LIMIT or remaining <= 0:
                stopped = "tree_rss" if rss > _TREE_LIMIT else "timeout"
                for process in active:
                    try:
                        process.kill()
                    except psutil.NoSuchProcess:
                        pass
                psutil.wait_procs(list(active), timeout=5)
                break
            delay = max(0, min(remaining, _PERIOD - (time.monotonic() - tick)))
            if child.poll() is None:
                try:
                    child.wait(timeout=delay)
                except (psutil.TimeoutExpired, subprocess.TimeoutExpired):
                    pass
            else:
                time.sleep(delay)
        code = child.wait(timeout=5)
        seconds = time.monotonic() - start
    result = {
        "exit": code,
        "seconds": seconds,
        "peak_single_bytes": peak_single,
        "peak_tree_bytes": peak_tree,
        "scratch_bytes": scratch,
        "sampled_process_count": len(counters),
        "read_bytes": sum(r for r, _ in counters.values()),
        "write_bytes": sum(w for _, w in counters.values()),
    }
    if stopped:
        result["stopped"] = stopped
    return result
