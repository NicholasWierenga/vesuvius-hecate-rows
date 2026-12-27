"""Read trusted, stationary, completed Hecate Rows pairs for local viewing.

Only the selected strips touch volume chunks. A missing chunk is a Zarr fill.
Paired metadata cannot establish completeness or identify a damaged copy.
The evaluated interval is declared by metadata. Outside it we do no reads.
"""
from collections import OrderedDict
from contextlib import closing, contextmanager, nullcontext
from io import BytesIO
from pathlib import Path
import stat
from threading import Lock

import numpy as np
from numcodecs import blosc
from PIL import Image
from PIL import __version__ as PILLOW_VERSION

from profiles import metadata, parse, QueryError


SIDE = 256
RADIUS = 64
CACHE_TILES = 256                 # 16 MiB decoded, plus bookkeeping
MAX_PIXELS = 384 * 1024**2        # 384 MiB cached in Pillow mode L
MAX_AXIS = 131072
MAX_VIEW = 2048
LARGE_CROP = 32 * 1024**2
BAND_PIXELS = 4 * 1024**2
_OPEN_LOCK = Lock()
_ZERO = np.zeros((SIDE, SIDE), dtype=np.uint8)


class PairError(ValueError):
    """A diagnostic suitable for a local viewer, without filesystem details."""


def _check(ok, message):
    if not ok:
        raise PairError(message)


def _stamp(path, directory=False):
    value = path.stat(follow_symlinks=False)
    expected = stat.S_ISDIR if directory else stat.S_ISREG
    _check(expected(value.st_mode) and not (
        getattr(value, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    ), "Expected plain local files and directories.")
    return value.st_size, value.st_mtime_ns


@contextmanager
def _checked_size():
    # Pillow applies a process-wide guard both on open and on crop. All uses
    # here follow explicit dimension checks. Restore its guard on all exits.
    with _OPEN_LOCK:
        previous = Image.MAX_IMAGE_PIXELS
        try:
            Image.MAX_IMAGE_PIXELS = MAX_PIXELS
            yield
        finally:
            Image.MAX_IMAGE_PIXELS = previous


def _read_map(path, w, h):
    # Check the PNG header first. Pillow exposes some lower bit depths as L.
    with path.open("rb") as stream:
        header = stream.read(26)
    _check(header == b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
           + w.to_bytes(4, "big") + h.to_bytes(4, "big") + b"\x08\x00",
           "Expected a matching 8-bit grayscale PNG.")
    with _checked_size():
        with Image.open(path, formats=["PNG"]) as png:
            _check(png.mode == "L" and png.size == (w, h) and png.n_frames == 1
                   and "transparency" not in png.info, "Invalid head image.")
            png.verify()
        image = Image.open(path, formats=["PNG"])
    try:
        image.load()
        image.info.clear()
        return image
    except Exception:
        image.close()
        raise


def _reduce_crop(image, x, y, w, h, ow, oh):
    """Preserve both uint8 BOX roundings and the integer origin of each axis."""
    # Pillow 13.0.0 Resample.c chooses the pass order from crop dimensions.
    # Split only the axis that is untouched by the first pass.
    vertical = h - oh > 2 * (w - ow)
    extent, length = (w, h) if vertical else (h, w)
    step = max(1, BAND_PIXELS // length)
    with closing(Image.new("L", (w, oh) if vertical else (ow, h))) as stage:
        for i in range(0, extent, step):
            n = min(step, extent - i)
            if vertical:
                box, size, at = (x+i, y, x+i+n, y+h), (n, oh), (i, 0)
            else:
                box, size, at = (x, y+i, x+w, y+i+n), (ow, n), (0, i)
            with _checked_size():
                band = image.crop(box)
            with closing(band), closing(band.resize(size, Image.Resampling.BOX)) as first:
                stage.paste(first, at)
        return stage.resize((ow, oh), Image.Resampling.BOX)


class Pair:
    """Read-only local data. Calls are serialized to bound map scratch and cache."""

    def __init__(self, root):
        self._lock = Lock()
        self._cache = OrderedDict()
        self._decoded = 0
        self._stats = dict(hits=0, misses=0, present=0, fill=0, peak_cache_bytes=0)
        try:
            base = Path(root).absolute()
            _check(not str(base).startswith(("//", "\\\\")), "Use a local bundle.")
            _stamp(base, directory=True)
            self._folder = base / "volume.zarr"
            self._files = (base / "image.json", self._folder / ".zarray",
                           self._folder / ".zattrs", base / "image.png")
            self._original = self._stamps()
            _check(all(size <= 65536 for size, _ in self._original[1:4]),
                   "Oversized metadata.")
            shape, self.pitch, self.reverse, self.lo, self.hi = metadata(base)
            self.nz, self.h, self.w = shape
            _check(max(self.h, self.w) <= MAX_AXIS and self.h * self.w <= MAX_PIXELS
                   and self.nz < 2**31, "Pair exceeds viewer size limits.")
            # Python equality permits True == 1 and 0.0 == 0 in JSON fields.
            spec = parse(self._files[1].read_bytes())
            side = parse(self._files[0].read_bytes())
            attrs = parse(self._files[2].read_bytes())
            # A demo remains a demo when reopened via its directory. The absence
            # of this declaration does not authenticate a real model output.
            self.generated = False
            if "synthetic_demo" in side or "synthetic_demo" in attrs:
                flag = side.get("synthetic_demo")
                _check(type(flag) is bool and attrs.get("synthetic_demo") is flag,
                       "Inconsistent generated-data markers.")
                self.generated = flag
            _check(all(type(i) is int for i in [*side["shape_yx"], *spec["chunks"],
                                                spec["fill_value"], spec["zarr_format"]]),
                   "Expected integer dimensions and fill.")
            self._image = _read_map(self._files[-1], self.w, self.h)
            self._stationary()
        except PairError:
            raise
        except QueryError as error:
            raise PairError(str(error)) from None
        except Exception:
            raise PairError("Cannot open this local pair. Check files and metadata.") from None

    def _stamps(self):
        return [_stamp(self._folder, directory=True), *(_stamp(p) for p in self._files)]

    def _stationary(self):
        _check(self._image is not None and self._stamps() == self._original,
               "Pair closed or changed. Reopen a verified complete bundle.")

    def _tile(self, i, row, col):
        key = i, row, col
        if key in self._cache:
            self._stats["hits"] += 1
            self._cache.move_to_end(key)
            return self._cache[key]
        path = self._folder / f"{self.lo+i}.{row}.{col}"
        try:
            length, _ = _stamp(path)
        except FileNotFoundError:
            tile = _ZERO
        else:
            _check(16 <= length <= SIDE*SIDE + 1024, "Invalid volume chunk length.")
            with path.open("rb") as stream:
                data = stream.read(length + 1)
            _check(len(data) == length and int.from_bytes(data[12:16], "little") == length
                   and int.from_bytes(data[4:8], "little") == SIDE*SIDE,
                   "Invalid Blosc frame length.")
            tile = np.frombuffer(blosc.decompress(data), np.uint8).reshape(SIDE, SIDE)
            h, w = self.h - row * SIDE, self.w - col * SIDE
            _check(not tile[h:, :].any() and not tile[:, w:].any(),
                   "Nonzero padding outside the map.")
        self._stats["misses"] += 1
        self._stats["fill" if tile is _ZERO else "present"] += 1
        if len(self._cache) == CACHE_TILES:
            _, evicted = self._cache.popitem(last=False)
            if evicted is not _ZERO:
                self._decoded -= evicted.nbytes
        self._cache[key] = tile
        if tile is not _ZERO:
            self._decoded += tile.nbytes
            self._stats["peak_cache_bytes"] = max(self._decoded, self._stats["peak_cache_bytes"])
        return tile

    def _strip(self, coord, fixed, vertical, *, column_storage=None):
        limit = self.h if vertical else self.w
        start, stop = max(coord - RADIUS, 0), min(coord + RADIUS + 1, limit)
        rows = np.empty((self.hi - self.lo, stop - start), dtype=np.uint8)
        block, offset = divmod(fixed, SIDE)
        for tile_index in range(start // SIDE, (stop-1) // SIDE + 1):
            origin = tile_index * SIDE
            a, b = max(start, origin), min(stop, origin + SIDE)
            row, col = (tile_index, block) if vertical else (block, tile_index)
            selected = column_storage is not None and a <= coord < b
            for i in range(len(rows)):
                tile = self._tile(i, row, col)
                if selected:
                    # Only absent chunks use the sentinel, even on cache hits.
                    column_storage.append("fill" if tile is _ZERO else "stored")
                line = tile[:, offset] if vertical else tile[offset, :]
                rows[i, a-start:b-start] = line[a-origin:b-origin]
        return dict(start=start, rows=rows.tolist())

    def info(self):
        return dict(shape_zyx=[self.nz, self.h, self.w], sampling_um=self.pitch,
                    reverse_z=self.reverse, evaluated_z_interval=[self.lo, self.hi],
                    probability_divisor=255, z_native=list(range(self.lo, self.hi)))

    def stats(self):
        """Cache lookups. Present and fill classify successful misses only."""
        with self._lock:
            return self._stats.copy()

    def inspect(self, x, y):
        """Two centered strips and their intersection. All rows use native Z."""
        _check(type(x) is type(y) is int and 0 <= x < self.w and 0 <= y < self.h,
               "Expected integer X and Y within the map.")
        with self._lock:
            try:
                self._stationary()
                storage = []
                xz = self._strip(x, y, False, column_storage=storage)
                yz = self._strip(y, x, True)
                column = [line[x - xz["start"]] for line in xz["rows"]]
                self._stationary()
                return dict(x=x, y=y, head2d_u8=self._image.getpixel((x, y)),
                            head3d_u8=column, head3d_storage=storage,
                            column_support="unknown", xz=xz, yz=yz)
            except PairError:
                raise
            except Exception:
                raise PairError("Cannot read the selected volume chunks.") from None

    def map_png(self, x, y, w, h, out_w, out_h):
        """In-bounds rectangle, unscaled or BOX reduced. No source metadata."""
        _check(all(type(n) is int for n in (x, y, w, h, out_w, out_h))
               and 0 <= x and x + w <= self.w and 0 <= y and y + h <= self.h
               and 1 <= out_w <= min(w, MAX_VIEW) and 1 <= out_h <= min(h, MAX_VIEW),
               "Invalid map rectangle or output size.")
        with self._lock:
            try:
                self._stationary()
                # Borrow the resident map for full-frame reductions only.
                # Pillow can round a translated resize box differently from a crop.
                if (x, y, w, h) == (0, 0, self.w, self.h) and (out_w, out_h) != (w, h):
                    source = nullcontext(self._image)
                elif PILLOW_VERSION == "13.0.0" and w * h > LARGE_CROP:
                    source = closing(_reduce_crop(self._image, x, y, w, h, out_w, out_h))
                else:
                    with _checked_size():
                        source = self._image.crop((x, y, x+w, y+h))
                with source as crop, BytesIO() as out:
                    if (out_w, out_h) == crop.size:
                        crop.save(out, format="PNG")
                    else:
                        with crop.resize((out_w, out_h), Image.Resampling.BOX) as tile:
                            tile.save(out, format="PNG")
                    return out.getvalue()
            except PairError:
                raise
            except Exception:
                raise PairError("Cannot read the map rectangle.") from None

    def close(self):
        with self._lock:
            if self._image is not None:
                self._image.close()
                self._image = None
            self._cache.clear()
            self._decoded = 0
