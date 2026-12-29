# SPDX-License-Identifier: MIT
"""Restartable paired Hecate strips on a trusted local filesystem.

The owner holds an exclusive writer lock and authenticates the entire job.
Only a directory rename makes an encoded strip visible. This protocol tolerates
a process stopping. It provides no power-loss, adversarial or rollback guarantee.
Private journal data is separate from the final standard output bundle.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import stat

import numpy as np


def _new_file(path, data):
    """Create one fresh private member and close it before returning."""
    view = memoryview(data).cast("B")
    with path.open("xb") as target:
        if target.write(view) != view.nbytes:
            raise OSError("short journal member write")


def _fresh_pending(root):
    token = os.urandom(16).hex()
    for prefix in ("strip-", "ticket-", "closed-"):
        if os.path.lexists(root / (prefix + token)):
            raise FileExistsError("journal nonce already used")
    candidate = root / ("pending-" + token)
    candidate.mkdir(mode=0o700)
    return candidate


def _active(work):
    # The engine checks its dedicated workspace too. Standalone users must
    # not silently start a new journal beside a case-renamed one.
    with os.scandir(work) as entries:
        for entry in entries:
            key = entry.name.casefold()
            if key == "identity-changed":
                raise ValueError("journal workspace retired after identity change")
            if key == "rows-v1" and entry.name != "rows-v1":
                raise ValueError("journal directory name changed case")


def _bootstrap(root, binding):
    """Only an empty or interrupted bootstrap may acquire a new identity."""
    root.mkdir(mode=0o700, exist_ok=True)
    _real_dir(root)
    identity = root / "identity"
    if os.path.lexists(identity):
        return None
    for child in root.iterdir():
        if not re.fullmatch(r"pending-[0-9a-f]{32}", child.name):
            raise ValueError("missing journal identity with persisted records")
        _real_dir(child)
    pending = _fresh_pending(root)
    _new_file(pending / "identity", binding.encode("ascii"))
    (pending / "identity").rename(identity)
    # Reuse only this session's own new empty directory for its first strip.
    return pending


def _id_json(value):
    # Validate exact JSON types before relying on the encoder. In particular,
    # integer keys would otherwise collide with their string representations.
    kind = type(value)
    if kind is dict:
        for key, child in value.items():
            if type(key) is not str:
                raise ValueError("registration keys must be strings")
            key.encode("utf-8")
            _id_json(child)
    elif kind in (list, tuple):
        # Both represent JSON arrays and intentionally have the same identity.
        for child in value:
            _id_json(child)
    elif kind is str:
        value.encode("utf-8")
    elif value is not None and kind not in (int, float, bool):
        raise ValueError("registration must contain only JSON values")


def _binding(registration, shape, span):
    """Commit caller-supplied identities and physical Z registration only."""
    if (type(shape) is not tuple or len(shape) != 3
            or any(type(n) is not int or not 0 < n <= 2**20 for n in shape)):
        raise ValueError("invalid ZYX dimensions for the paired finalizer")
    if (type(span) is not tuple or len(span) != 2
            or any(type(n) is not int for n in span)
            or not 0 <= span[0] < span[1] <= shape[0]):
        raise ValueError("invalid half-open evaluated Z interval")
    # Match the finalizer's admission before any predictor work is committed.
    evaluated = span[1] - span[0]
    tiles = ((shape[1] + 255) // 256) * ((shape[2] + 255) // 256)
    if evaluated > 62 or tiles * evaluated > 2**27:
        raise ValueError("evaluated depth or paired finalizer tile budget exceeded")
    if type(registration) is not dict:
        raise ValueError("registration must be a JSON object")
    try:
        _id_json(registration)
        data = {"registration": registration, "shape": shape, "span": span}
        canonical = json.dumps(data, sort_keys=True, separators=(",", ":"),
                               ensure_ascii=True, allow_nan=False).encode("ascii")
    except (ValueError, TypeError, RecursionError, OverflowError) as exc:
        raise ValueError("expected finite acyclic JSON registration") from exc
    return hashlib.sha256(b"hecate-rows/journal/v1\0" + canonical).hexdigest()


def _id_entry(path, kind):
    item = path.lstat()
    if (not kind(item.st_mode)
            or (os.name == "nt" and item.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT)):
        raise ValueError("unexpected file type, link or reparse point")
    return item


def _real_dir(path):
    """Existing absolute directory in a trusted, stationary local tree."""
    if not isinstance(path, Path) or not path.is_absolute() or ".." in path.parts:
        raise ValueError("expected an absolute directory without parent traversal")
    if os.name == "nt" and len(path.drive) != 2:
        raise ValueError("use a local drive path")
    for parent in reversed(path.parents):
        _id_entry(parent, stat.S_ISDIR)
    _id_entry(path, stat.S_ISDIR)
    return path


def _raw(path, cap):
    """Read one small journal record after checking the parent chain."""
    if not isinstance(path, Path) or type(cap) is not int or cap < 0:
        raise ValueError("expected a path and nonnegative byte cap")
    _real_dir(path.parent)
    return _raw_member(path, cap)


def _raw_member(path, cap):
    """Read one leaf under a previously checked, stationary directory."""
    entry = _id_entry(path, stat.S_ISREG)
    if entry.st_nlink != 1:
        raise ValueError("expected single-link journal member")
    size = entry.st_size
    if not 0 <= size <= cap:
        raise ValueError("journal body exceeds byte cap")
    with path.open("rb") as source:
        current = os.fstat(source.fileno())
        if (not stat.S_ISREG(current.st_mode) or current.st_size != size
                or current.st_nlink != 1):
            raise ValueError("journal body changed before reading")
        contents = source.read(size)
        if len(contents) != size or source.read(1):
            raise ValueError("journal body changed while reading")
    return contents


def _validate_codec(codec):
    from numcodecs import Blosc

    if type(codec) is not Blosc:
        raise ValueError("expected the paired Blosc encoder")
    config = codec.get_config()
    fixed = dict(id="blosc", cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE, blocksize=0)
    if any(config.get(key) != value for key, value in fixed.items()):
        raise ValueError("unexpected paired Blosc settings")
    # The public v2 sink infers typesize from a contiguous uint8 ndarray.
    # numcodecs 0.16.5 keeps explicit overrides outside get_config().
    for unit in (config.get("typesize"), getattr(codec, "typesize", None),
                 getattr(codec, "_typesize", None)):
        if unit is not None and (type(unit) is not int or unit != 1):
            raise ValueError("expected one-byte Blosc elements")


def _new_codec():
    from numcodecs import Blosc

    codec = Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE)
    _validate_codec(codec)
    return codec


def _validate_frame_header(data):
    from struct import unpack_from

    if type(data) is not bytes or not 16 <= len(data) <= 65536 + 16:
        raise ValueError("invalid paired frame length")
    version, fmt, flags, unit, size, block, encoded = unpack_from("<4BIII", data)
    # Blosc 1, Zstd with bitshuffle. Both splitting choices and copy mode are valid.
    if (version, fmt, unit) != (2, 1, 1) or flags not in (0x84, 0x86, 0x94, 0x96):
        raise ValueError("unexpected paired frame encoding")
    if size != 65536 or encoded != len(data) or not 1 <= block <= size:
        raise ValueError("inconsistent paired frame sizes")
    if flags & 2:
        if encoded != 16 + size:
            raise ValueError("wrong Blosc copy length")
    elif encoded <= 16 + 4 * ((size + block - 1) // block):
        raise ValueError("incomplete Blosc frame")


def _encode_slab(codec, planes):
    """Yield occupied plane offsets and immutable v2 chunk bodies synchronously."""
    import numpy as np

    _validate_codec(codec)
    if (type(planes) is not np.ndarray or planes.ndim != 3 or planes.dtype != np.uint8
            or min(planes.shape) < 1 or max(planes.shape[1:]) > 256):
        raise ValueError("expected a clipped uint8 ZYX slab")
    _, height, width = planes.shape
    frame = None
    for offset, plane in enumerate(planes):
        if plane.any():
            if frame is None:
                frame = np.zeros((256, 256), dtype=np.uint8)
            frame[:height, :width] = plane
            data = bytes(codec.encode(frame))
            _validate_frame_header(data)
            yield offset, data


def _check_frame(codec, data, height, width):
    """After digest verification, validate a stored plane against its clipped tile."""
    import numpy as np

    if any(type(v) is not int or not 1 <= v <= 256 for v in (height, width)):
        raise ValueError("invalid paired tile extent")
    _validate_codec(codec)
    _validate_frame_header(data)
    try:
        plane = np.frombuffer(codec.decode(data), dtype=np.uint8).reshape(256, 256)
    except (TypeError, ValueError, RuntimeError, BufferError, OverflowError) as exc:
        raise ValueError("invalid paired frame body") from exc
    if plane[height:, :].any() or plane[:height, width:].any():
        raise ValueError("nonzero paired frame padding")
    if not plane[:height, :width].any():
        raise ValueError("all-zero paired frame must be omitted")


class _Strip:
    """One pending strip. The journal owns failure state, sealing and rename."""

    def __init__(self, pending: Path, top, shape, span, codec):
        depth, height, width = shape
        lo, hi = span
        if (any(type(v) is not int for v in (depth, height, width, lo, hi, top))
                or width <= 0 or not 0 <= lo < hi <= depth
                or not 0 <= top < height or top % 256):
            raise ValueError("invalid strip geometry")
        self._pending, self._codec = pending, codec
        self._top, self._height, self._width = top, min(256, height - top), width
        self._z, self._count = lo, hi - lo
        self._x = self._row = 0
        self._map = None
        self._files = {}
        self._closed = False

    def _save(self, name, data):
        if name in self._files:
            raise RuntimeError("repeated strip member")
        _new_file(self._pending / name, data)
        self._files[name] = hashlib.sha256(data).hexdigest()

    def write3(self, z, y, x, planes):
        if (self._closed or self._x == self._width
                or any(type(v) is not int for v in (z, y, x))
                or (z, y, x) != (self._z, self._top, self._x)):
            raise ValueError("unexpected depth tile order or coordinates")
        width = min(256, self._width - x)
        if (type(planes) is not np.ndarray or planes.dtype != np.uint8
                or planes.shape != (self._count, self._height, width)):
            raise ValueError("expected a clipped physical-depth uint8 slab")
        last = -1
        for offset, body in _encode_slab(self._codec, planes):
            if (type(offset) is not int or not last < offset < self._count
                    or not isinstance(body, bytes) or not body):
                raise ValueError("invalid encoded plane or order")
            self._save(f"{z + offset}.{y // 256}.{x // 256}", body)
            last = offset
        # Even a fully omitted slab advances the geometric coverage.
        self._x += width

    def write2(self, row):
        if self._closed or self._x != self._width or self._row == self._height:
            raise ValueError("unexpected map row or incomplete depth coverage")
        if (type(row) is not np.ndarray or row.dtype != np.uint8
                or row.shape != (self._width,)):
            raise ValueError("expected one full-width uint8 map row")
        if self._map is None:
            self._map = np.empty((self._height, self._width), dtype=np.uint8)
        self._map[self._row] = row
        self._row += 1

    def finish(self):
        if self._closed or self._x != self._width or self._row != self._height:
            raise ValueError("strip already closed or incomplete")
        self._closed = True
        self._save("rows.u8", memoryview(self._map).cast("B"))
        self._map = None
        return self._files


# At 2**20 columns and 62 planes, at most 253,952 entries of 87 bytes each.
_LEDGER_SEAL_CAP = 32 * 1024 * 1024
_LEDGER_TICKET_CAP = 4096
_LEDGER_NAME = re.compile(r"(pending|ticket|strip|closed)-([0-9a-f]{32})")
_LEDGER_KEY = re.compile(r"(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}")
_LEDGER_DIGEST = re.compile(r"[0-9a-f]{64}")
_LEDGER_GENESIS = "0" * 64


def _ledger_hash(value):
    if type(value) is not str or not _LEDGER_DIGEST.fullmatch(value):
        raise ValueError("invalid journal digest")


def _ledger_bytes(record, cap):
    data = json.dumps(record, ensure_ascii=True, sort_keys=True, allow_nan=False,
                      separators=(",", ":")).encode("ascii")
    if len(data) > cap:
        raise ValueError("journal record too large")
    return data


def _ledger_record(path, cap, keys):
    data = _raw(path, cap)
    obj = json.loads(data)
    # Re-encoding also rejects duplicate keys, reordered fields and trailing text.
    if type(obj) is not dict or obj.keys() != keys or _ledger_bytes(obj, cap) != data:
        raise ValueError("noncanonical journal record")
    return obj, data


def _ledger_fields(top, stop, binding, files, previous):
    _ledger_hash(binding)
    _ledger_hash(previous)
    if (type(top) is not int or type(stop) is not int or top < 0 or top % 256
            or not top < stop <= top + 256
            or (top == 0) != (previous == _LEDGER_GENESIS)):
        raise ValueError("invalid strip range or predecessor")
    if type(files) is not dict or "rows.u8" not in files:
        raise ValueError("missing strip rows")
    for name, digest in files.items():
        if type(name) is not str or (name != "rows.u8" and not _LEDGER_KEY.fullmatch(name)):
            raise ValueError("invalid strip member name")
        _ledger_hash(digest)


def _seal(root, pending, top, stop, binding, files, previous):
    """Install a witness before the sole strip commit, under exclusive ownership.

    All bodies must already be closed. Neither failure nor restart cleans up or
    reuses a pending directory. This covers process interruption, not power loss.
    """
    _real_dir(root)
    match = _LEDGER_NAME.fullmatch(pending.name)
    if pending.parent != root or not match or match[1] != "pending":
        raise ValueError("invalid pending strip")
    _real_dir(pending)
    _ledger_fields(top, stop, binding, files, previous)
    record = dict(binding=binding, files=files, previous=previous, top=top, stop=stop)
    seal = _ledger_bytes(record, _LEDGER_SEAL_CAP)
    digest = hashlib.sha256(seal).hexdigest()
    witness = _ledger_bytes(dict(binding=binding, seal=digest, top=top), _LEDGER_TICKET_CAP)
    ticket = root / ("ticket-" + match[2])
    committed = root / ("strip-" + match[2])
    closed = root / ("closed-" + match[2])
    if any(os.path.lexists(path) for path in (ticket, committed, closed)):
        raise FileExistsError("journal nonce already in use")
    _new_file(pending / "seal.json", seal)
    _new_file(pending / "ticket", witness)
    # Same local filesystem. The witness can never be partially published.
    (pending / "ticket").rename(ticket)
    pending.rename(committed)
    # A stopped process can leave ticket + strip. Once this rename succeeds,
    # moving the strip back to pending cannot resemble an interrupted commit.
    ticket.rename(closed)
    return committed, digest


def _ledger_index(root, binding, height):
    """Order small tickets before loading any per-file manifests."""
    _real_dir(root)
    _ledger_hash(binding)
    if type(height) is not int or height < 1:
        raise ValueError("invalid journal height")
    entries = {}
    identity_seen = False
    for path in root.iterdir():
        if path.name == "identity":
            identity_seen = True
            continue
        match = _LEDGER_NAME.fullmatch(path.name)
        if not match:
            raise ValueError("unexpected journal entry")
        kind, nonce = match.groups()
        if kind in ("pending", "strip"):
            _real_dir(path)
        entries.setdefault(nonce, {})[kind] = path
    if not identity_seen:
        raise ValueError("missing journal identity")

    ordered = []
    for group in entries.values():
        if ("pending" in group) == ("strip" in group):
            raise ValueError("orphan ticket or conflicting journal directories")
        if "closed" in group:
            if "ticket" in group or "pending" in group:
                raise ValueError("conflicting or rolled-back closed strip")
            marker = group["closed"]
        elif "ticket" in group:
            marker = group["ticket"]
        else:
            if "strip" in group:
                raise ValueError("committed strip is missing its ticket")
            continue
        ticket, _ = _ledger_record(marker, _LEDGER_TICKET_CAP, {"binding", "seal", "top"})
        if ticket["binding"] != binding:
            raise ValueError("ticket from another registration")
        _ledger_hash(ticket["seal"])
        top = ticket["top"]
        if type(top) is not int or not 0 <= top < height or top % 256:
            raise ValueError("invalid strip ticket position")
        if "pending" in group:
            # A stop on either side of the ticket rename may leave partial files.
            # Never inspect them, count them as committed or use them on restart.
            continue
        ordered.append((top, group["strip"], ticket["seal"]))
    ordered.sort(key=lambda entry: entry[0])
    if any(top != i * 256 for i, (top, _, _) in enumerate(ordered)):
        raise ValueError("duplicate or missing strip ticket")
    return ordered


def _scan(root, binding, height):
    """Yield strips in order. Exhaust on admission and verify each strip's bodies.

    An isolated missing directory or ticket is observable even at the tail.
    Coordinated removal of both tail records, or a rollback to an earlier
    on-disk state, needs an independent external anchor to detect.
    """
    previous = _LEDGER_GENESIS
    for top, path, expected in _ledger_index(root, binding, height):
        obj, data = _ledger_record(path / "seal.json", _LEDGER_SEAL_CAP,
                                   {"binding", "files", "previous", "top", "stop"})
        digest = hashlib.sha256(data).hexdigest()
        del data
        if digest != expected or obj["binding"] != binding:
            raise ValueError("strip seal or registration mismatch")
        _ledger_fields(**obj)
        if (obj["top"] != top or obj["stop"] != min(height, top + 256)
                or obj["previous"] != previous):
            raise ValueError("inconsistent strip sequence")
        previous = digest
        yield top, obj["stop"], path, obj["files"], digest
        del obj


def _strip_inventory(path, top, shape, span, files, *, sealed=True):
    """Validate one complete strip namespace before opening a payload body."""
    depth, height, width = shape
    lo, hi = span
    if (type(sealed) is not bool
            or any(type(n) is not int for n in (depth, height, width, lo, hi, top))
            or not 0 <= lo < hi <= depth or width <= 0
            or not 0 <= top < height or top % 256):
        raise ValueError("invalid journal strip geometry or state")
    rows = min(256, height - top)
    columns = (width + 255) // 256
    if (type(files) is not dict or "rows.u8" not in files
            or len(files) > 1 + columns * (hi - lo)):
        raise ValueError("invalid journal strip inventory")

    order = []
    for name, digest in files.items():
        if (type(name) is not str or type(digest) is not str
                or not re.fullmatch(r"[0-9a-f]{64}", digest)):
            raise ValueError("invalid journal name or digest format")
        if name == "rows.u8":
            continue
        if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", name):
            raise ValueError("invalid journal chunk name")
        z, ty, tx = map(int, name.split("."))
        if (name != f"{z}.{ty}.{tx}" or not lo <= z < hi
                or ty != top // 256 or not 0 <= tx < columns):
            raise ValueError("noncanonical or out-of-strip chunk")
        order.append((tx, z, name, digest))

    # Inspect only literal, already approved names. Never join an unchecked key.
    _strip_names(path, files, sealed=sealed)
    order.sort()  # One global tile Y, then numeric tile X and physical Z.
    return rows, order


def _strip_names(path, files, *, sealed=True):
    _real_dir(path)
    unseen = set(files)
    if sealed:
        unseen.add("seal.json")
    with os.scandir(path) as listing:
        for entry in listing:
            if entry.name not in unseen:
                raise ValueError("unexpected journal strip member")
            unseen.remove(entry.name)
    if unseen:
        raise ValueError("missing declared journal strip member")


def _strip_body(path, cap, digest):
    data = _raw_member(path, cap)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("changed journal strip content (digest mismatch)")
    return data


def _strip_map(path, size, digest):
    data = _strip_body(path / "rows.u8", size, digest)
    if len(data) != size:
        raise ValueError("changed journal row length")
    return data


def _verify_strip(path, top, shape, span, codec, files, *, sealed=True):
    """Rehash before sealing. On admission also decode every committed frame."""
    rows, order = _strip_inventory(path, top, shape, span, files, sealed=sealed)
    width = shape[2]
    _strip_map(path, rows * width, files["rows.u8"])
    for tx, _, name, digest in order:
        data = _strip_body(path / name, 65552, digest)
        if sealed:
            _check_frame(codec, data, rows, min(256, width - 256 * tx))
        else:
            # Only the fresh local encoder supplies these pre-seal digests.
            _validate_frame_header(data)
        del data


def _verified_rows(path, top, shape, files):
    """Rehash before yielding any row. Admission already checked the exact Z span."""
    _strip_names(path, files)
    rows = min(256, shape[1] - top)
    width = shape[2]
    body = _strip_map(path, rows * width, files["rows.u8"])
    for row in np.frombuffer(body, dtype=np.uint8).reshape(rows, width):
        yield row.copy()


def _verified_chunks(path, top, shape, span, files, read=None):
    """Rehash one literal chunk at a time. The consuming writer keeps it immutable."""
    _, order = _strip_inventory(path, top, shape, span, files)
    for _, _, name, digest in order:
        member = path / name
        if read is None:
            _strip_body(member, 65552, digest)
            yield name, member, digest
        else:
            body = read(member, 65552)
            if (type(body) is not bytes or not 16 <= len(body) <= 65552
                    or hashlib.sha256(body).hexdigest() != digest):
                raise ValueError("changed journal frame during transfer")
            yield name, body, digest
            del body


class Journal:
    """Append-only strips. Discard this instance after any failed write.

    Caller supplies independently trusted, stationary sources and registration,
    plus an existing absolute work directory under a cooperative exclusive lock.
    The registration must cover all numerical settings and effective software.
    """

    def __init__(self, path, registration, shape, span):
        self.path = _real_dir(path)
        _active(self.path)
        self.shape, self.span = shape, span
        self.binding = _binding(registration, shape, span)
        self._root = self.path / "rows-v1"
        self._codec = _new_codec()
        self._strip = None
        self._ready = False
        self._start = 0
        self._receipts = []
        try:
            self._pending = _bootstrap(self._root, self.binding)
            self._identity()
            for top, stop, folder, files, digest in self._records():
                _verify_strip(folder, top, shape, span, self._codec, files)
                self._receipts.append((folder.name, digest))
                self._start = stop
                del files
        except OSError as exc:
            raise ValueError("missing or unreadable journal identity, seal or body") from exc
        self._ready = True

    @property
    def start(self):
        """First uncommitted global Y. This is the full height after completion."""
        return self._start

    def _identity(self):
        _active(self.path)
        if _raw(self._root / "identity", 64) != self.binding.encode("ascii"):
            raise ValueError("journal registration, shape or span changed")

    def _records(self):
        yield from _scan(self._root, self.binding, self.shape[1])
        self._identity()

    def _enter(self):
        if not self._ready:
            raise RuntimeError("journal failed or busy. Reopen from committed state")
        self._ready = False
        if self._start == self.shape[1]:
            raise ValueError("journal already complete")

    def write3(self, z, y, x, planes):
        """Consume a clipped native-order tile before the first row in its strip."""
        self._enter()
        if self._strip is None:
            if self._pending is None:
                self._pending = _fresh_pending(self._root)
            self._strip = _Strip(self._pending, self._start, self.shape, self.span, self._codec)
        self._strip.write3(z, y, x, planes)
        self._ready = True

    def write2(self, row):
        """Copy a full-width map row, without publishing it."""
        self._enter()
        if self._strip is None:
            raise ValueError("map row before depth tiles")
        self._strip.write2(row)
        self._ready = True

    def commit(self):
        """Seal exactly one complete strip. No previous frame is reopened here."""
        self._enter()
        if self._strip is None:
            raise ValueError("missing pending strip")
        top = self._start
        stop = min(self.shape[1], top + 256)
        previous = self._receipts[-1][1] if self._receipts else _LEDGER_GENESIS
        files = self._strip.finish()
        self._identity()
        _verify_strip(self._pending, top, self.shape, self.span, self._codec,
                      files, sealed=False)
        folder, digest = _seal(self._root, self._pending, top, stop, self.binding,
                               files, previous)
        self._receipts.append((folder.name, digest))
        self._strip = self._pending = None
        self._start = stop
        self._ready = True

    def _stream(self, maps, read=None):
        if not self._ready or self._start != self.shape[1]:
            raise RuntimeError("complete committed journal required")
        count = 0
        try:
            self._identity()
            for top, stop, folder, files, digest in self._records():
                if (count >= len(self._receipts)
                        or self._receipts[count] != (folder.name, digest)):
                    raise ValueError("committed journal strip changed")
                if maps:
                    yield from _verified_rows(folder, top, self.shape, files)
                else:
                    yield from _verified_chunks(folder, top, self.shape, self.span, files, read)
                del files
                count += 1
            if count != len(self._receipts):
                raise ValueError("committed journal strip missing")
        except OSError as exc:
            raise ValueError("missing or unreadable committed journal member") from exc

    def rows(self):
        """Iterate owned map rows. Require full exhaustion before acceptance."""
        return self._stream(True)

    def chunks(self):
        """Yield encoded frames by tile Y, tile X, then physical Z."""
        return self._stream(False)

    def frames(self, read):
        """Pass through one checked immutable frame from the finalizer's reader.

        read(path, 65552) must enforce the same stationary, regular-file policy.
        This is optional. Ordinary chunks() retains its rehash-before-yield rule.
        """
        if not callable(read):
            raise TypeError("expected a trusted frame reader")
        return self._stream(False, read)
