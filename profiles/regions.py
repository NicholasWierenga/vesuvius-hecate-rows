"""Read a completed local hecate-rows-roi-v1 set without scanning its pixels.

Trust the producer and keep the directory stationary. Validation can detect
inconsistencies and changed metadata, but cannot authenticate the declared
origin of a crop, prove volume completeness or protect against racing writers.
"""
from contextlib import contextmanager
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import stat
import zlib

from pair_data import MAX_AXIS, MAX_PIXELS, Pair, PairError
from profiles import metadata, parse


MAX_REGIONS = 256
MAX_INDEX_BYTES = 128 * 1024
CHANGED = "Region set changed. Reopen a verified complete export."


class LaunchError(PairError):
    """A fixed diagnostic about the optional launch record, without its contents."""


def _require(ok, message):
    if not ok:
        raise PairError(message)


@contextmanager
def _local_read():
    try:
        yield
    except PairError:
        raise
    except Exception:
        raise PairError("Cannot read this region set. Check local files and metadata.") from None


def _stamp(path, *, directory=False):
    info = path.lstat()
    plain = stat.S_ISDIR if directory else stat.S_ISREG
    _require(plain(info.st_mode) and not (
        getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    ), "Expected plain local directories and files.")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def _document(path, limit=65536):
    stamp = _stamp(path)
    _require(0 < stamp[2] <= limit, "Empty or oversized region metadata.")
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    _require(len(raw) == stamp[2], CHANGED)
    return raw, (stamp, sha256(raw).digest())


def _index(root):
    # Walk from the drive down before touching any descendant. Check ancestor
    # identities only, since siblings can legitimately change.
    ancestors = tuple(_stamp(p, directory=True)[:2] for p in (*reversed(root.parents), root))
    raw, key = _document(root / "index.json", MAX_INDEX_BYTES)
    launch = root / "launch.json"
    try:
        launch.lstat()
    except FileNotFoundError:
        return raw, (ancestors, key, None), None
    note, stamp = _document(launch)
    return raw, (ancestors, key, stamp), note


def _check_launch(raw, index, common):
    """Compare only facts independently recorded by the index and the paired outputs."""
    if raw is None:
        return
    try:
        record = parse(raw.decode("utf-8"))
    except (ValueError, RecursionError):
        record = None
    if type(record) is not dict or record.get("format") != "hecate-rows-launch-v1":
        raise LaunchError("Invalid or unsupported launch.json.")
    # Match the producer's compact JSON array, including order and repeated boxes.
    boxes = [row["box_xyxy"] for row in index["regions"]]
    digest = sha256(json.dumps(boxes, separators=(",", ":")).encode("ascii")).hexdigest()
    shape = record.get("shape_zyx")
    if (shape != index["parent_shape_zyx"] or any(type(n) is not int for n in shape)
            or record.get("boxes_sha256") != digest):
        raise LaunchError("The parent shape or ordered boxes disagree with launch.json.")
    pitch, reverse, _, _, _, stride, precision, checkpoint = common
    pins = record.get("pins_sha256")
    if (record.get("spacing_um") != pitch or record.get("reverse_z") is not reverse
            or type(record.get("stride")) is not int or record["stride"] != stride
            or record.get("precision") != precision or type(pins) is not dict
            or {k for k in pins if k.endswith(".pth")} != {checkpoint}):
        raise LaunchError("The pair settings disagree with launch.json.")


def _rosette_marker(record):
    return (record.get("synthetic_demo") is True
            and record.get("checkpoint_loaded") is False
            and record.get("generator") == "roi/example.py")


def _mapping(raw):
    index = parse(raw.decode("utf-8"))
    core = {"format", "parent_shape_zyx", "regions"}
    example = core | {"synthetic_demo", "checkpoint_loaded", "generator"}
    _require(type(index) is dict and (index.keys() == core or
             (index.keys() == example and _rosette_marker(index)))
             and index["format"] == "hecate-rows-roi-v1", "Unexpected region index.")
    shape, rows = index["parent_shape_zyx"], index["regions"]
    _require(type(shape) is list and len(shape) == 3
             and all(type(n) is int and 0 < n < 2**31 for n in shape), "Invalid parent shape.")
    _require(type(rows) is list and 1 <= len(rows) <= MAX_REGIONS,
             f"Expected 1 to {MAX_REGIONS} ordered regions.")
    _, height, width = shape
    for i, row in enumerate(rows, 1):
        _require(type(row) is dict and row.keys() == {"bundle", "box_xyxy"}
                 and row["bundle"] == f"region-{i:04d}", "Unexpected region name or order.")
        box = row["box_xyxy"]
        _require(type(box) is list and len(box) == 4 and all(type(n) is int for n in box),
                 "Expected four integer region bounds.")
        x, y, right, bottom = box
        _require(0 <= x < right <= width and 0 <= y < bottom <= height,
                 "Empty region or bounds outside the parent grid.")
    # Only the public viewer fields are ever sent to the browser.
    return {k: index[k] for k in ("format", "parent_shape_zyx", "regions")}, _rosette_marker(index)


def _probe(folder):
    volume = folder / "volume.zarr"
    directories = _stamp(folder, directory=True), _stamp(volume, directory=True)
    side, a = _document(folder / "image.json")
    spec, b = _document(volume / ".zarray")
    attrs, c = _document(volume / ".zattrs")
    png = folder / "image.png"
    image = _stamp(png)
    with png.open("rb") as stream:
        header = stream.read(33)
    return (side, spec, attrs, header), (directories, a, b, c, image, header)


def _validate(folder, nz, box, documents, rosettes):
    x, y, right, bottom = box
    w, h = right - x, bottom - y
    shape, pitch, reverse, lo, hi = metadata(folder)
    _require(shape == (nz, h, w) and max(w, h) <= MAX_AXIS and w*h <= MAX_PIXELS,
             "Region dimensions disagree or exceed viewer limits.")
    raw_side, raw_spec, raw_attrs, header = documents
    side, spec, attrs = map(parse, (raw_side, raw_spec, raw_attrs))
    for record in (side, attrs):
        if rosettes or record.get("generator") == "roi/example.py":
            _require(rosettes and _rosette_marker(record), "Inconsistent rosette demo markers.")
    _require(all(type(v) is int for v in (*spec["chunks"], spec["fill_value"], spec["zarr_format"])),
             "Expected integer Zarr parameters.")
    generated = False
    if "synthetic_demo" in side or "synthetic_demo" in attrs:
        generated = side.get("synthetic_demo")
        _require(type(generated) is bool and attrs.get("synthetic_demo") is generated,
                 "Inconsistent generated-data markers.")
    _require(len(header) == 33 and header[:16] == b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR"
             and header[16:24] == w.to_bytes(4, "big") + h.to_bytes(4, "big")
             and header[24:28] == b"\x08\x00\x00\x00" and header[28] in (0, 1)
             and zlib.crc32(header[12:29]) == int.from_bytes(header[29:], "big"),
             "Expected a matching grayscale PNG header.")
    return (pitch, reverse, lo, hi, side["central_depth"], side["stride"],
            side["precision"], side["checkpoint"]), generated


class Regions:
    """Caller serializes operations, including all use of the borrowed Pair."""

    def __init__(self, root):
        self._active = self._pair = None
        self._closed = False
        self._entries = []
        with _local_read():
            path = Path(root)
            _require(not str(path).startswith(("//", "\\\\")) and ".." not in path.parts
                     and (not path.drive or path.is_absolute()), "Supply a local region directory.")
            self._root = path.absolute()
            raw, self._key, launch = _index(self._root)
            self._summary, rosettes = _mapping(raw)
            nz = self._summary["parent_shape_zyx"][0]
            common, generated = None, False
            for row in self._summary["regions"]:
                folder = self._root / row["bundle"]
                documents, key = _probe(folder)
                fields, marked = _validate(folder, nz, row["box_xyxy"], documents, rosettes)
                _require(common is None or fields == common, "Region sampling or head settings disagree.")
                _require(common is None or generated == marked,
                         "Generated and unmarked bundles cannot be mixed.")
                common, generated = fields, marked
                self._entries.append((folder, key))
            _check_launch(launch, self._summary, common)
            pitch, reverse, lo, hi, *_ = common
            self._summary.update(sampling_um=pitch, reverse_z=reverse,
                                 evaluated_z_interval=[lo, hi], generated=generated)
            self._stationary()

    def _stationary(self):
        _require(not self._closed, "Region set is closed.")
        _require(_index(self._root)[1] == self._key, CHANGED)

    def _checked_folder(self, i):
        folder, key = self._entries[i]
        _require(_probe(folder)[1] == key, CHANGED)
        return folder

    def manifest(self):
        with _local_read():
            self._stationary()
            for i in range(len(self._entries)):
                self._checked_folder(i)
            return deepcopy(self._summary)

    def _discard(self):
        if self._pair is not None:
            self._pair.close()
        self._active = self._pair = None

    def pair(self, i):
        """Borrow one map and cache until switch or close. Use zero-based ordinals."""
        _require(type(i) is int and 0 <= i < len(self._entries), "Invalid region ordinal.")
        with _local_read():
            self._stationary()
            if self._active != i:
                self._discard()
            folder = self._checked_folder(i)
            if self._pair is None:
                opened = Pair(folder)
                try:
                    self._stationary()
                    self._checked_folder(i)
                except Exception:
                    opened.close()
                    raise
                self._active, self._pair = i, opened
            return self._pair

    def close(self):
        self._closed = True
        self._discard()
