# SPDX-License-Identifier: MIT
"""Publish a complete local journal as one standard paired Hecate bundle.

One writer has exclusive use of the stationary journal and destination parent.
Failed staging directories remain private. No power-loss or rollback guarantee.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import struct
import tempfile
from types import SimpleNamespace
import zlib

import numpy as np

from hecate_rows import Rows, Sink, describe
from stream_core import Plan


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _identity(info, directory=False):
    valid = (stat.S_ISDIR(info.st_mode) if directory else
             stat.S_ISREG(info.st_mode) and info.st_nlink == 1)
    _require(valid and not getattr(info, "st_file_attributes", 0) & 0x441400,
             "expected an ordinary local directory or single-link file")
    # Windows path and descriptor queries can disagree on the meaning of ctime.
    stamp = info.st_birthtime_ns if os.name == "nt" else info.st_ctime_ns
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, stamp


def _stamp(path, directory=False):
    return _identity(path.lstat(), directory)


def _read(path, limit):
    before = _stamp(path)
    _require(0 < before[2] <= limit, "unexpected file length")
    with path.open("rb") as stream:
        opened = os.fstat(stream.fileno())
        _require(_identity(opened) == before, "file changed at open")
        body = stream.read(before[2] + 1)
        end = os.fstat(stream.fileno())
        _require(len(body) == before[2] and _identity(end) == before
                 and opened.st_ctime_ns == end.st_ctime_ns, "file changed during read")
    _require(_stamp(path) == before, "file changed after read")
    return body


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _metadata(path):
    def unique(items):
        result = dict(items)
        _require(len(result) == len(items), "duplicate metadata property")
        return result

    doc = json.loads(_read(path, 65536).decode("utf-8"), object_pairs_hook=unique)
    _require(type(doc) is dict, "expected a metadata object")
    return doc


def _expected(job, sidecar, attrs):
    _require(isinstance(job, Plan) and type(job.reverse) is bool
             and type(job.batch) is int and type(job.step) is int
             and all(type(n) is int and 0 < n <= 2**20 for n in job.shape), "invalid plan")
    z, h, w = job.shape
    lo, hi = job.span
    _require(0 <= lo < hi <= z and
             (hi-lo)*((h+255)//256)*((w+255)//256) <= 2**27, "tile budget")
    _require(type(sidecar) is dict and type(attrs) is dict
             and sidecar.get("precision") in ("bf16", "fp32"), "invalid sidecar")
    args = SimpleNamespace(checkpoint=Path(f"hecate_{job.nominal:.1f}um.pth"),
                           precision=sidecar["precision"])
    wanted = describe(job, args)
    _require(_canonical((sidecar, attrs)) == _canonical(wanted), "metadata differs from plan")
    header = dict(zarr_format=2, dtype="|u1", shape=list(job.shape), order="C",
                  chunks=[1, 256, 256], filters=None, fill_value=0, dimension_separator=".",
                  compressor=dict(id="blosc", cname="zstd", clevel=3, shuffle=2, blocksize=0))
    return _canonical((*wanted, header))


def _layout(bundle, expected):
    _stamp(bundle, True)
    missing = {"image.json", "image.png", "volume.zarr"}
    with os.scandir(bundle) as items:
        for item in items:
            _require(item.name in missing, "unexpected bundle entry")
            missing.remove(item.name)
    _require(not missing, "incomplete bundle")
    volume = bundle / "volume.zarr"
    _stamp(volume, True)
    _stamp(bundle / "image.png")
    side = _metadata(bundle / "image.json")
    attrs = _metadata(volume / ".zattrs")
    header = _metadata(volume / ".zarray")
    header.setdefault("dimension_separator", ".")
    _require(type(header.get("compressor")) is dict, "invalid compressor")
    header["compressor"].setdefault("blocksize", 0)
    _require(_canonical((side, attrs, header)) == expected, "unexpected paired metadata")


def _png_unfilter(frame, previous):
    """Reconstruct one grayscale8 scanline. Stock Sub uses a byte prefix sum."""
    mode = frame[0]
    samples = np.frombuffer(frame, dtype="u1", offset=1)
    if mode == 0:
        return samples
    if mode == 1:
        return samples.cumsum(dtype="u1")
    _require(mode in (2, 3, 4), "unexpected PNG filter")
    if previous is None:
        previous = np.zeros_like(samples)
    if mode == 2:
        return samples + previous

    # Average and Paeth are sequential. Use Python integers for the predictor.
    result = bytearray(len(samples))
    left = corner = 0
    for i, (value, above) in enumerate(zip(memoryview(samples), memoryview(previous))):
        if mode == 3:
            prediction = (left + above) // 2
        else:
            p = left + above - corner
            a, b, c = abs(p - left), abs(p - above), abs(p - corner)
            prediction = left if a <= b and a <= c else above if b <= c else corner
        result[i] = left = (value + prediction) & 255
        corner = above
    return np.frombuffer(result, dtype="u1")


def _png_digest(path, h, w):
    """Read one plain grayscale PNG once. Hold only bounded chunks and rows."""
    before = _stamp(path)
    _require(0 < before[2] <= 2*h*(w+1) + 131072, "unexpected PNG length")
    pixels = hashlib.sha256()
    inflate = zlib.decompressobj()
    pending = bytearray()
    previous = None
    rows = 0

    with path.open("rb") as source:
        opened = os.fstat(source.fileno())
        _require(_identity(opened) == before, "PNG changed at open")

        def take(n):
            data = source.read(n)
            _require(len(data) == n, "truncated PNG")
            return data

        _require(take(8) == b"\x89PNG\r\n\x1a\n", "PNG signature")
        _require(take(8) == struct.pack(">I4s", 13, b"IHDR"), "PNG header")
        header = take(13)
        _require(header == struct.pack(">II5B", w, h, 8, 0, 0, 0, 0), "PNG layout")
        _require(take(4) == struct.pack(">I", zlib.crc32(b"IHDR" + header)), "PNG header CRC")
        while True:
            length, kind = struct.unpack(">I4s", take(8))
            _require((kind == b"IDAT" and length < 2**31) or
                     (kind == b"IEND" and length == 0), "unexpected PNG chunk")
            crc = zlib.crc32(kind)
            while length:
                data = take(min(length, 65536))
                length -= len(data)
                crc = zlib.crc32(data, crc)
                while data:
                    try:
                        part = inflate.decompress(data, 131072)
                    except zlib.error as exc:
                        raise ValueError("PNG deflate stream") from exc
                    _require(not inflate.unused_data and
                             (part or len(inflate.unconsumed_tail) < len(data)),
                             "trailing or stalled PNG stream")
                    data = inflate.unconsumed_tail
                    offset = 0
                    while offset < len(part):
                        end = min(offset + w + 1 - len(pending), len(part))
                        pending.extend(part[offset:end])
                        offset = end
                        if len(pending) == w + 1:
                            _require(rows < h, "excess PNG rows")
                            previous = _png_unfilter(pending, previous)
                            pixels.update(previous)
                            rows += 1
                            pending = bytearray()
            _require(take(4) == struct.pack(">I", crc), "PNG chunk CRC")
            if kind == b"IEND":
                _require(inflate.eof and not pending and rows == h and not source.read(1),
                         "incomplete PNG or bytes after end")
                break
        end = os.fstat(source.fileno())
        _require(_identity(end) == before and end.st_ctime_ns == opened.st_ctime_ns,
                 "PNG changed during read")
    _require(_stamp(path) == before, "PNG changed during verification")
    return pixels.digest()


def _image(journal, path, job, write_png):
    """Bind the exact ordered journal rows to one complete decoded map."""
    _, h, w = job.shape
    expected = hashlib.sha256()
    count = 0
    exhausted = False

    def rows():
        nonlocal count, exhausted
        for row in journal.rows():
            _require(count < h and isinstance(row, np.ndarray) and
                     row.dtype == np.uint8 and row.shape == (w,), "invalid journal row")
            line = np.ascontiguousarray(row)
            expected.update(line)
            count += 1
            yield line
        exhausted = True

    stream = rows()
    try:
        if write_png is None:
            for _ in stream:
                pass
        else:
            _require(not os.path.lexists(path), "PNG destination exists")
            write_png(Rows((h, w), stream), path)
            # The writer may have called next exactly h times. Require it to
            # consume all h itself, then force the journal's final checks.
            _require(count == h, "PNG writer did not consume all rows")
            _require(next(stream, None) is None, "extra journal row")
        _require(count == h and exhausted, "incomplete journal row stream")
    finally:
        stream.close()
    _require(_png_digest(path, h, w) == expected.digest(), "PNG differs from journal")


def _tiles(journal, folder, job, create):
    """Read every delivered frame once. Implicit fill follows from exact key equality."""
    from numcodecs import blosc

    depth, h, w = job.shape
    lo, hi = job.span
    _require(type(create) is bool and
             all(type(n) is int and 0 < n <= 2**20 for n in (depth, h, w)) and
             type(lo) is type(hi) is int and 0 <= lo < hi <= depth, "tile geometry")
    ny, nx = (h + 255) // 256, (w + 255) // 256
    slots = (hi - lo) * ny * nx
    _require(slots <= 2**27, "tile inventory exceeds 16 MiB")
    expected = bytearray((slots + 7) // 8)

    def address(name):
        _require(type(name) is str and re.fullmatch(r"[0-9]{1,7}(?:\.[0-9]{1,7}){2}", name),
                 "invalid volume key")
        z, y, x = map(int, name.split("."))
        _require(name == f"{z}.{y}.{x}" and lo <= z < hi and y < ny and x < nx,
                 "noncanonical or exterior volume key")
        i = ((z - lo) * ny + y) * nx + x
        return y, x, i // 8, 1 << (i % 8)

    def check_frame(raw, y, x):
        _require(16 <= len(raw) <= 65552, "encoded frame size")
        version, codec, flags, unit, n, block, size = struct.unpack_from("<4B3I", raw)
        _require(version == 2 and codec == 1 and flags in (0x84, 0x86, 0x94, 0x96)
                 and unit == 1 and n == 65536 and 0 < block <= n and size == len(raw),
                 "invalid Blosc frame header")
        if flags & 2:
            _require(size == 16 + n, "invalid Blosc copy length")
        else:
            blocks = (n + block - 1) // block
            _require(size > 16 + 4 * blocks, "incomplete Blosc block table or payload")
        try:
            decoded = blosc.decompress(raw)
        except RuntimeError as exc:
            raise ValueError("invalid Blosc frame") from exc
        _require(len(decoded) == n, "decoded frame size")
        tile = np.frombuffer(decoded, dtype=np.uint8).reshape(256, 256)
        rows, cols = min(256, h - y * 256), min(256, w - x * 256)
        _require(not tile[rows:].any() and not tile[:, cols:].any(), "nonzero frame padding")
        _require(bool(tile[:rows, :cols].any()), "stored all-zero frame")

    before = _stamp(folder, True)
    stored = encoded = 0
    for name, src, digest in journal.chunks():
        y, x, i, bit = address(name)
        _require(not (expected[i] & bit), "duplicate journal tile")
        _require(type(digest) is str and re.fullmatch("[0-9a-f]{64}", digest),
                 "invalid journal tile digest")
        path = folder / name
        if create:
            _require(isinstance(src, Path) and src.is_absolute(), "journal tile path")
            original = _read(src, 65552)
            _require(hashlib.sha256(original).hexdigest() == digest, "journal tile changed")
            with path.open("xb") as output:
                _require(output.write(original) == len(original), "short frame write")
            raw = _read(path, 65552)
            _require(raw == original, "frame copy differs")
            del original
        else:
            raw = _read(path, 65552)
            _require(hashlib.sha256(raw).hexdigest() == digest, "frame digest differs")
        check_frame(raw, y, x)
        expected[i] |= bit
        stored += 1
        encoded += len(raw)
        del raw

    # Each directory entry consumes one unique bit. A count match then also
    # proves every expected key was present, even for a wholly empty volume.
    if create:
        before = _stamp(folder, True)
    metadata = {".zarray", ".zattrs"}
    seen = 0
    with os.scandir(folder) as entries:
        for entry in entries:
            if entry.name in metadata:
                _stamp(Path(entry.path))
                metadata.remove(entry.name)
                continue
            _, _, i, bit = address(entry.name)
            _require(bool(expected[i] & bit), "unexpected volume entry")
            expected[i] ^= bit
            seen += 1
    _require(not metadata and seen == stored and before == _stamp(folder, True),
             "volume inventory changed or incomplete")
    return stored, encoded


def _target(journal, out, job):
    _require(type(journal.start) is int and journal.start == job.shape[1],
             "journal not fully committed")
    for key in ("shape", "span"):
        wanted = getattr(job, key)
        _require(tuple(getattr(journal, key, wanted)) == tuple(wanted), "journal plan mismatch")
    out = Path(out)
    _require(out.is_absolute() and out.name and ".." not in out.parts
             and not out.as_posix().startswith("//"), "use an absolute local destination")
    if os.name == "nt":
        _require(all(":" not in p and not p.endswith((" ", ".")) and not Path(p).is_reserved()
                     for p in out.parts[1:]), "ambiguous Windows destination")
    for parent in reversed(out.parents):
        _stamp(parent, True)
    if hasattr(journal, "path"):
        root = Path(journal.path).resolve(strict=True)
        # The engine retires a workspace when final input verification fails.
        # A complete row count cannot override that decision, even on reopen.
        try:
            (root / "IDENTITY-CHANGED").lstat()
        except FileNotFoundError:
            pass
        else:
            raise ValueError("journal retired after failed identity recheck")
        target = out.parent.resolve(strict=True) / out.name
        _require(not target.is_relative_to(root) and not root.is_relative_to(target),
                 "separate the journal and output")
    return out


def _fresh(out):
    try:
        out.lstat()
    except FileNotFoundError:
        return
    raise FileExistsError("destination already exists")


def _pair(journal, out, job, sidecar, attrs, write_png):
    expected = _expected(job, sidecar, attrs)
    out = _target(journal, out, job)
    binding = getattr(journal, "binding", None)
    create = write_png is not None
    if create:
        _fresh(out)
        bundle = Path(tempfile.mkdtemp(dir=out.parent, prefix=".pending-"))
        Sink(bundle / "volume.zarr", job, attrs)
        with (bundle / "image.json").open("x", encoding="utf-8") as f:
            f.write(json.dumps(sidecar, indent=2, allow_nan=False) + "\n")
    else:
        bundle = out
        _layout(bundle, expected)
    _image(journal, bundle / "image.png", job, write_png)
    count, size = _tiles(journal, bundle / "volume.zarr", job, create)
    _layout(bundle, expected)
    _target(journal, out, job)
    _require(getattr(journal, "binding", None) == binding, "journal binding changed")
    report = dict(rows=job.shape[1], chunk_files=int(count), encoded_bytes=int(size))
    if create:
        # Exclusive parent is required. POSIX rename may replace an empty directory.
        _fresh(out)
        os.rename(bundle, out)
    return report


def finalize(journal, out, job, sidecar, attrs, write_png):
    """Stage and verify a fresh bundle. Leave any failed stage in place."""
    _require(callable(write_png), "PNG writer required")
    return _pair(journal, out, job, sidecar, attrs, write_png)


def verify(journal, out, job, sidecar, attrs):
    """Compare to a trusted, fully bound journal. This does not certify process exit."""
    return _pair(journal, out, job, sidecar, attrs, None)
