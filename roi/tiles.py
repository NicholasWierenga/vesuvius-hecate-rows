"""Bounded, random-access uint8 input windows for a Hecate Rows plan."""
from collections import OrderedDict
import sys

import numpy as np


def _integer(value, name, minimum=1):
    if (isinstance(value, bool) or not isinstance(value, (int, np.integer))
            or not minimum <= int(value) <= sys.maxsize):
        raise ValueError(f"{name} must be an integer in [{minimum}, {sys.maxsize}]")
    return int(value)


def _zyx(values, name):
    if not isinstance(values, (tuple, list)) or len(values) != 3:
        raise ValueError(f"{name} must contain three positive ZYX dimensions")
    return tuple(_integer(n, name) for n in values)


class TileReader:
    """Read an immutable local array. One reader per serial consumer.

    cache_bytes limits retained uint8 tile payload. The caller's source and
    output, an in-flight source result, codec workspace and Python overhead
    are separate. All counters are logical array operations.
    """

    def __init__(self, plan, volume, *, cache_bytes):
        shape = _zyx(plan.shape, "plan shape")
        if (_zyx(volume.shape, "source shape") != shape
                or np.dtype(volume.dtype) != np.uint8 or np.ma.isMaskedArray(volume)):
            raise ValueError("expected a matching unmasked uint8 ZYX source")
        z, self._h, self._w = shape
        self._p = _integer(plan.side, "side")
        self._d = _integer(plan.depth, "depth")
        start = _integer(plan.begin, "begin", 0)
        stop = start + self._d
        if stop > z or not isinstance(plan.reverse, (bool, np.bool_)):
            raise ValueError("invalid depth selection or reverse flag")
        self._z = slice(start, stop)
        self._reverse = bool(plan.reverse)

        chunks = getattr(volume, "chunks", None)
        self._chunks = None if chunks is None else _zyx(chunks, "source chunks")
        cy, cx = (self._p, self._p) if self._chunks is None else self._chunks[1:]
        self._ty, self._tx = min(cy, self._h), min(cx, self._w)
        maximum = self._d * self._ty * self._tx
        self._limit = _integer(cache_bytes, "cache_bytes")
        if self._limit < maximum:
            raise ValueError(f"cache_bytes must hold one selected tile ({maximum} bytes)")

        self._volume = volume
        self._cache = OrderedDict()
        self._resident = self._peak = self._hits = self._evictions = 0
        self._reads = self._read_bytes = 0
        self._copies = self._active = self._copied = 0
        self._failed = False

    def _tile(self, top, left):
        key = (top, left)
        if key in self._cache:
            self._cache.move_to_end(key)
            self._hits += 1
            return self._cache[key]

        bottom, right = min(top + self._ty, self._h), min(left + self._tx, self._w)
        shape = self._d, bottom - top, right - left
        size = self._d * (bottom - top) * (right - left)
        while self._resident + size > self._limit:
            self._resident -= self._cache.popitem(last=False)[1].nbytes
            self._evictions += 1

        block = self._volume[self._z, top:bottom, left:right]
        if (not isinstance(block, np.ndarray) or np.ma.isMaskedArray(block)
                or block.shape != shape or block.dtype != np.uint8):
            raise ValueError(f"short or invalid source tile at {(top, left)}")
        # Detach strided views, memmaps and backend scratch. Reverse once per miss.
        tile = np.array(block[::-1] if self._reverse else block, order="C", copy=True)
        self._cache[key] = tile
        self._resident += size
        self._peak = max(self._peak, self._resident)
        self._reads += 1
        self._read_bytes += size
        return tile

    def copy(self, y, x, out) -> bool:
        """Overwrite out including bottom/right padding. Return any nonzero voxel."""
        if self._failed:
            raise RuntimeError("discard this reader after a failed copy")
        y, x = _integer(y, "y", 0), _integer(x, "x", 0)
        p = self._p
        if y >= self._h or x >= self._w:
            raise ValueError("window origin outside source")
        if (not isinstance(out, np.ndarray) or np.ma.isMaskedArray(out)
                or out.dtype != np.uint8 or out.shape != (self._d, p, p)
                or not out.flags.writeable):
            raise ValueError("expected a writable uint8 (depth, side, side) destination")
        if isinstance(self._volume, np.ndarray) and np.may_share_memory(out, self._volume):
            raise ValueError("source and destination must be separate")

        bottom, right = min(y + p, self._h), min(x + p, self._w)
        dy, dx = bottom - y, right - x
        ty, tx = self._ty, self._tx
        try:
            for top in range(y - y % ty, bottom, ty):
                a, b = max(top, y), min(top + ty, bottom)
                for left in range(x - x % tx, right, tx):
                    c, d = max(left, x), min(left + tx, right)
                    out[:, a-y:b-y, c-x:d-x] = self._tile(top, left)[
                        :, a-top:b-top, c-left:d-left
                    ]
            if dy < p:
                out[:, dy:, :] = 0
            if dx < p:
                out[:, :dy, dx:] = 0
            active = bool(out.any())
        except Exception:
            self._failed = True
            self._cache.clear()
            self._resident = 0
            out.fill(0)
            raise
        self._copies += 1
        self._active += int(active)
        self._copied += self._d * dy * dx
        return active

    def stats(self) -> dict:
        """Return a JSON-safe snapshot. See TILES.md for counter definitions."""
        touches = None
        if self._chunks is not None:
            cz = self._chunks[0]
            touches = self._reads * ((self._z.stop - 1) // cz - self._z.start // cz + 1)
        return dict(
            copies=self._copies, active=self._active, copied_bytes=self._copied,
            padding_bytes=self._copies * self._d * self._p**2 - self._copied,
            tile_shape=[self._d, self._ty, self._tx],
            source_chunks=None if self._chunks is None else list(self._chunks),
            tile_reads=self._reads, read_bytes=self._read_bytes, chunk_touches=touches,
            cache_hits=self._hits, cache_evictions=self._evictions,
            cache_tiles=len(self._cache), cache_bytes=self._resident,
            cache_peak_bytes=self._peak, cache_limit_bytes=self._limit,
            failed=self._failed,
        )
