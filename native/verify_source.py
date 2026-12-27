# SPDX-License-Identifier: MIT
"""Offline check of an independently identified, bare PHerc0009B T2 L0 array."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
from typing import NamedTuple


class _Layout(NamedTuple):
    shape: tuple[int, int, int]
    chunks: tuple[int, int, int]
    present: int
    original_header_bytes: int


_NATIVE = _Layout((109, 14682, 21231), (109, 128, 128), 18092, 208)


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _identity(info, directory=False):
    # Reparse, offline, recall-on-open and recall-on-data-access attributes.
    _require(not getattr(info, "st_file_attributes", 0) & 0x441400,
             "use fully local, direct entries")
    if directory:
        _require(stat.S_ISDIR(info.st_mode), "expected an ordinary directory")
    else:
        _require(stat.S_ISREG(info.st_mode) and info.st_nlink == 1,
                 "expected a regular file with one link")
    stamp = info.st_birthtime_ns if os.name == "nt" else info.st_ctime_ns
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, stamp


def _local(root):
    raw = os.fspath(root)
    _require(isinstance(raw, str) and raw and "://" not in raw
             and not raw.replace("\\", "/").startswith("//"), "use a local path")
    path = Path(os.path.abspath(raw))
    if os.name == "nt":
        import ctypes
        _require(re.fullmatch("[A-Za-z]:", path.drive)
                 and all(":" not in part for part in path.parts[1:]), "invalid local drive path")
        drive_type = ctypes.windll.kernel32.GetDriveTypeW(ctypes.c_wchar_p(path.anchor))
        _require(drive_type in (2, 3, 6), "a local volume is required")
    for parent in reversed(path.parents):
        _identity(parent.lstat(), True)
    _identity(path.lstat(), True)
    return path


def _entries(folder, maximum):
    with os.scandir(folder) as items:
        for i, item in enumerate(items):
            _require(i < maximum, "unexpected extra members")
            yield item.name


def _index(name, limit):
    _require(re.fullmatch(r"0|[1-9][0-9]*", name) and int(name) < limit,
             "noncanonical index or unexpected stored boundary tile")
    return int(name)


def _snapshot(root, layout):
    """Inventory names and sizes before opening a body. Do not infer allowed gaps here."""
    _, h, w = layout.shape
    _, dy, dx = layout.chunks
    rows, cols = h // dy, w // dx
    size = math.prod(layout.chunks)
    dirs = {"": _identity(root.lstat(), True)}
    _require(set(_entries(root, 2)) == {".zarray", "0"}, "expected only .zarray and 0")
    head = _identity((root / ".zarray").lstat())
    chunks = root / "0"
    dirs["0"] = _identity(chunks.lstat(), True)
    files = {}
    for name in _entries(chunks, rows):
        y = _index(name, rows)
        folder = chunks / name
        dirs["0/" + name] = _identity(folder.lstat(), True)
        before = len(files)
        for column in _entries(folder, cols):
            x = _index(column, cols)
            record = _identity((folder / column).lstat())
            _require(record[2] == size, "wrong stored chunk length")
            files[y, x] = record
        _require(len(files) > before, "empty row directory")
    _require(len(dirs) == rows + 2 and len(files) == layout.present,
             "unexpected number of source rows or stored chunks")
    return head, dirs, files


def _read(path, before):
    _require(_identity(path.lstat()) == before, "entry changed before opening")
    with path.open("rb") as stream:
        _require(_identity(os.fstat(stream.fileno())) == before, "file changed at open")
        body = stream.read(before[2] + 1)
        _require(len(body) == before[2] and _identity(os.fstat(stream.fileno())) == before,
                 "file changed during read")
    _require(_identity(path.lstat()) == before, "entry changed after reading")
    return body


def _unique(items):
    result = dict(items)
    _require(len(result) == len(items), "duplicate metadata property")
    return result


def _canonical(value):
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return (text + "\n").encode("ascii")


def _header(root, info, layout):
    expected = _canonical(dict(zarr_format=2, shape=list(layout.shape), chunks=list(layout.chunks),
                               dtype="|u1", order="C", compressor=None, filters=None,
                               fill_value=0, dimension_separator="/"))
    _require(info[2] in (layout.original_header_bytes, len(expected)), "wrong header length")
    body = _read(root / ".zarray", info)
    parsed = json.loads(body.decode("utf-8"), object_pairs_hook=_unique)
    _require(_canonical(parsed) == expected, "wrong or ambiguous array descriptor")
    _require(len(body) == layout.original_header_bytes or body == expected,
             "expected exact canonical encoding")
    return body


def _verify(root, expected, layout):
    _require(type(expected) is str and re.fullmatch("[0-9a-f]{64}", expected),
             "supply an independent lowercase SHA-256")
    root = _local(root)
    before = _snapshot(root, layout)
    digest = hashlib.sha256()

    def add(name, body):
        hexdigest = hashlib.sha256(body).hexdigest()
        digest.update(f"{name}\n{hexdigest}\n".encode("ascii"))

    add(".zarray", _header(root, before[0], layout))
    files = before[2]
    for y, x in sorted(files):
        name = f"0/{y}/{x}"
        add(name, _read(root / name, files[y, x]))
    _require(_snapshot(_local(root), layout) == before, "source changed during verification")
    _require(digest.hexdigest() == expected, "input differs from the independent digest")
    _, h, w = layout.shape
    _, dy, dx = layout.chunks
    positions = ((h + dy - 1) // dy) * ((w + dx - 1) // dx)
    return dict(sha256=expected, present=len(files), absent=positions - len(files),
                bytes=len(files) * math.prod(layout.chunks), shape=list(layout.shape))


def verify(root: Path, expected: str) -> dict:
    """Verify a quiescent native input. The external digest binds gaps and exact header bytes."""
    return _verify(root, expected, _NATIVE)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("root", help="bare local L0 directory containing .zarray and 0")
    parser.add_argument("--expect-sha256", required=True, help="trusted addressed SHA-256")
    args = parser.parse_args()
    if not args.root.strip() or sum(v.partition("=")[0] == "--expect-sha256" for v in sys.argv[1:]) != 1:
        parser.error("supply one nonempty root and one expected identity")
    try:
        result = verify(Path(args.root), args.expect_sha256)
    except (ValueError, OSError) as exc:
        print(f"Source verification failed: {exc}", file=sys.stderr)
        return 1
    # The caller already has the private expected value. Keep it out of logs.
    print(json.dumps({**{k: v for k, v in result.items() if k != "sha256"},
                      "verified": True}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
