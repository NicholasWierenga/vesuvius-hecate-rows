"""Opt-in bounds for three Frontier arrays only. No global memory limit or fallback."""
from math import prod
from sys import maxsize

from stream_core import Plan
from . import frontier


def capacity(job):
    """Total pool, fringe and staging tile bytes. See FRONTIER.md for exclusions."""
    if (type(job) is not Plan or type(job.shape) is not tuple
            or type(job.reverse) is not bool or type(job.spacing) not in (float, int)
            or any(type(n) is not int or n < 1 for n in (*job.shape, job.batch, job.step))):
        raise ValueError("use a plain Plan with immutable Python scalars and positive integer sizes")
    if max(prod(job.shape), job.batch*job.depth*job.side**2*4) > maxsize:
        raise OverflowError("unsupported source or batch size")
    # Bound the planning sweep and Python section tables independently of the arena.
    if any(n > job.side + 65535*job.step for n in job.shape[1:]):
        raise ValueError("this adapter supports at most 65536 origins per axis")
    return frontier.geometry(job)["total"]


class _Source:
    def __init__(self, volume):
        self.volume = volume
        self.shape, self.dtype = tuple(volume.shape), volume.dtype
        chunks = getattr(volume, "chunks", None)
        if chunks is not None and (type(chunks) is not tuple or len(chunks) != 3
                                   or any(type(c) is not int or c <= 0 for c in chunks)):
            raise ValueError("expected positive integer ZYX chunks or None")
        self.chunks = chunks

    def __getitem__(self, box):
        return self.volume[box]


def limited(arena_bytes):
    """Return a six-argument CPU generator. Admission happens on the first next()."""
    if type(arena_bytes) is not int or not 0 < arena_bytes <= maxsize:
        raise ValueError("arena_bytes must be a positive integer byte count within sys.maxsize")

    def rows(job, volume, window, evaluate, write3, stats=None):
        required = capacity(job)
        if required > arena_bytes:
            raise MemoryError(f"pool + fringe + tile require {required} bytes, limit is {arena_bytes}")
        if stats is not None and (type(stats) is not dict or stats):
            raise ValueError("use a fresh empty stats dictionary")
        if not callable(evaluate) or not callable(write3):
            raise TypeError("both callbacks are required")
        yield from frontier.run(job, _Source(volume), window, evaluate, write3, stats)

    return rows
