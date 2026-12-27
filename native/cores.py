# SPDX-License-Identifier: MIT
"""Reproduce three partial native controls. Never starts a worker or loads a model."""

import argparse
import hashlib
import json
import math
import os
import re
import stat
import struct
import sys
import zlib
from itertools import batched, product
from pathlib import Path
from typing import NamedTuple


class Band(NamedTuple):
    name: str
    start: int  # full-field input rows [start, stop)
    stop: int
    lo: int     # full-field scored rows [lo, hi)
    hi: int


H, W = 14682, 21231
BANDS = (Band("first", 0, 768, 0, 512), Band("center", 6912, 7680, 7168, 7424),
         Band("tail", 13824, H, 14080, H))
HERE = Path(__file__).resolve().parent
WORKER = HERE.parent / "bench" / "worker.py"
RAW = 109 * 128 * 128


class Invalid(ValueError):
    """A fixed diagnostic that cannot contain operator-supplied content."""


def require(condition, reason):
    if not condition:
        raise Invalid(reason)


def starts(n):
    require(n >= 256, "short axis")
    return (*range(0, n - 256, 128), n - 256)


def touches(y, b):
    return y < b.hi and y + 256 > b.lo


def group_pairs(b, h, w):
    """Compare ordered pre-filter batches, including any out-of-core partner."""
    require(0 <= b.start <= b.lo < b.hi <= b.stop <= h, "invalid bounds")

    def groups(offset, size):
        slots = product((offset + y for y in starts(size)), starts(w))
        for i, group in enumerate(batched(slots, 2)):
            if any(touches(y, b) for y, x in group):
                yield i, group

    for (i, left), (j, right) in zip(groups(0, h), groups(b.start, b.stop - b.start),
                                     strict=True):
        require(left == right, "crop changes a contributing batch")
        yield i, j, left


def layout():
    rows = []
    for b in BANDS:
        groups = list(group_pairs(b, H, W))
        slots = [y for _, _, group in groups for y, x in group]
        n = (b.hi - b.lo) * W
        rows.append(dict(name=b.name, input_y=[b.start, b.stop], s_y=[b.lo, b.hi],
                         m_y=[b.lo - b.start, b.hi - b.start], pairs=len(groups),
                         companions=sum(not touches(y, b) for y in slots),
                         png_sites=n, all_z_sites=109*n, evaluated_sites=62*n))
    return rows


def commands(controls, worker):
    # The stock worker runs both passes internally. Keep argv as separate strings.
    return [[sys.executable, "-I", "-B", "-u", str(worker.absolute()), "M",
             str(p / "input.zarr"), str(p / "bundle"), "2.401", "0", "2", "bf16",
             str(p / "stats.json")] for p in (controls.absolute() / b.name for b in BANDS)]


def stamp(p, directory=False):
    s = p.lstat()
    valid = stat.S_ISDIR(s.st_mode) if directory else stat.S_ISREG(s.st_mode) and s.st_nlink == 1
    require(valid and not getattr(s, "st_file_attributes", 0) & 0x441400,  # reparse/offline/recall
            "expected local directory or single regular file")
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns


def exists(p):
    """An inaccessible key or marker must stop the operation."""
    try:
        p.lstat()
    except FileNotFoundError:
        return False
    return True


def local(p, new=False):
    require(not str(p).startswith(("//", "\\\\")), "local paths only")
    if os.name == "nt":
        require(all(part in (".", "..") or not (part.endswith((" ", ".")) or Path(part).is_reserved())
                    for part in p.parts if part != p.anchor), "ambiguous Windows name")
    p = Path(os.path.abspath(p))
    if os.name == "nt":
        import ctypes
        require(len(p.drive) == 2 and all(":" not in part for part in p.parts[1:]),
                "local drive path required")
        kind = ctypes.windll.kernel32.GetDriveTypeW(ctypes.c_wchar_p(p.anchor))
        require(kind in (2, 3, 6), "local drive required")
    for d in reversed(p.parents):
        stamp(d, True)
    if new:
        require(not exists(p), "fresh destination required")
        return p.parent.resolve(strict=True) / p.name
    stamp(p, True)
    return p.resolve(strict=True)


def separate(*paths):
    for p in paths:
        require(paths.count(p) == 1 and not any(q in p.parents for q in paths),
                "overlapping roots")


def read(p, limit=65536):
    before = stamp(p)
    require(0 < before[2] <= limit, "unexpected file length")
    with p.open("rb") as f:
        data = f.read(limit + 1)
    require(len(data) == before[2] and before == stamp(p), "file changed")
    return data


def put(p, data):
    with p.open("xb") as f:
        require(f.write(data) == len(data), "short write")


def canonical(doc):
    return json.dumps(doc, allow_nan=False, sort_keys=True, separators=(",", ":")).encode("ascii")


def document(p):
    def obj(fields):
        result = dict(fields)
        require(len(fields) == len(result), "duplicate JSON key")
        return result
    doc = json.loads(read(p).decode(), object_pairs_hook=obj)
    require(type(doc) is dict, "expected JSON object")
    canonical(doc)  # reject non-finite numbers
    return doc


def addressed(p, h, w, checked=None):
    """Read a numeric address or reuse verified readback digests after copying."""
    stamp(p, True)
    stamp(p / "0", True)
    require({v.name for v in p.iterdir()} == {".zarray", "0"}, "extra input entry")
    ny, nx = (h + 127) // 128, (w + 127) // 128
    allowed = {str(i) for i in range(ny)}
    listed = {d.name for d in (p / "0").iterdir()}
    require(listed <= allowed, "unexpected row")
    header = hashlib.sha256(read(p / ".zarray")).hexdigest()
    digest = hashlib.sha256(f".zarray\n{header}\n".encode("ascii"))
    for y in range(ny):
        d = p / "0" / str(y)
        if str(y) not in listed:
            continue
        stamp(d, True)
        names = {v.name for v in d.iterdir()}
        require(names, "unexpected empty row")
        for x in range(nx):
            if str(x) not in names:
                continue
            if checked is None:
                raw = read(d / str(x), RAW)
                require(len(raw) == RAW, "short input chunk")
                hexdigest = hashlib.sha256(raw).hexdigest()
            else:
                require((y, x) in checked, "unverified key")
                hexdigest = checked.pop((y, x))
            digest.update(f"0/{y}/{x}\n{hexdigest}\n".encode("ascii"))
            names.remove(str(x))
        require(not names, "extra input entry")
    require(not checked, "missing verified key")
    return digest.hexdigest()


def multiplicities(n):
    """Per-axis chunk requests of one unmodified pass before blank filtering."""
    counts = [0] * ((n+127)//128)
    for y in starts(n):
        for i in range(y//128, (y+255)//128 + 1):
            counts[i] += 1
    return counts


def project_band(parent, dest, band, h, w, create, masks=None):
    """Check exact translation, omissions and active support in bounded memory."""
    import numpy as np

    b = band
    pairs = list(group_pairs(b, h, w))
    require(b.start % 128 == 0 and (b.stop == h or b.stop % 128 == 0), "unaligned input")
    size = b.stop - b.start
    meta = dict(zarr_format=2, shape=[109, h, w], chunks=[109, 128, 128], dtype="|u1",
                compressor=None, filters=None, order="C", fill_value=0, dimension_separator="/")
    require(canonical(document(parent / ".zarray")) == canonical(meta), "input format")
    meta["shape"][1] = size
    separate(parent, dest)
    if create:
        dest.mkdir()
        (dest / "0").mkdir()
        put(dest / ".zarray", canonical(meta) + b"\n")
    stamp(dest, True)
    stamp(dest / "0", True)
    require(canonical(document(dest / ".zarray")) == canonical(meta), "band format")
    checked, misses = {}, 0
    fy, fx = multiplicities(size), multiplicities(w)
    # One byte per XY site, independent of the two output heads.
    active = np.zeros((size, w), dtype=bool)
    present = absent = 0
    for y, x in product(range(0, size, 128), range(0, w, 128)):
        src = parent / "0" / str((y + b.start) // 128) / str(x // 128)
        dst = dest / "0" / str(y // 128) / str(x // 128)
        if exists(dst.parent):
            stamp(dst.parent, True)
        if not exists(src):
            require(not exists(dst), "invented chunk")
            absent += 1
            misses += 2 * fy[y//128] * fx[x//128]
            continue
        raw = read(src, RAW)
        require(len(raw) == RAW, "input length")
        if create:
            dst.parent.mkdir(exist_ok=True)
            put(dst, raw)
        require(raw == read(dst, RAW), "changed band payload")
        checked[y//128, x//128] = hashlib.sha256(raw).hexdigest()
        view = active[y:y+128, x:x+128]
        data = np.frombuffer(raw, dtype=np.uint8).reshape(109, 128, 128)
        view[:] = data[22:86, :view.shape[0], :view.shape[1]].any(axis=0)
        present += 1

    # Byte equality and identical footprints imply identical per-slot active bits.
    scored = extras = live_pairs = 0
    for _, _, group in pairs:
        live = False
        for y, x in group:
            j = y - b.start
            if active[j:j+256, x:x+256].any():
                live = True
                if touches(y, b):
                    scored += 1
                else:
                    extras += 1
        live_pairs += live
    if masks is not None:
        masks[b.name] = active[b.lo-b.start:b.hi-b.start].copy()
    return dict(name=b.name, present=present, absent=absent, pairs=len(pairs),
                active_slots=scored, active_companions=extras, active_pairs=live_pairs,
                m_reads=2*sum(fy)*sum(fx), m_misses=misses,
                address=addressed(dest, size, w, checked))


def verify_original(source, expected):
    stamp(HERE / "verify_source.py")
    sys.path.insert(0, str(HERE))
    import verify_source
    require(Path(verify_source.__file__).resolve() == HERE / "verify_source.py", "wrong verifier")
    result = verify_source.verify(source, expected)
    require(canonical(result) == canonical(dict(shape=[109, H, W], sha256=expected,
                                                present=18092, absent=998, bytes=32309706752)),
            "unexpected verification result")


def project(source, expected, controls, create, masks=None, *, defer_completion=False):
    if create:
        # Windows short names and alternate volume spellings may alias the same directory.
        for parent in controls.absolute().parents:
            require(not parent.samefile(source) and not parent.samefile(HERE.parent),
                    "keep controls outside the source and software")
    verify_original(source, expected)
    if create:
        controls.mkdir()
        (controls / "INCOMPLETE").touch(exist_ok=False)
    reports = []
    for b in BANDS:
        p = controls / b.name
        if create:
            p.mkdir()
        stamp(p, True)
        reports.append(project_band(source, p / "input.zarr", b, H, W, create, masks))
    parent = hashlib.sha256(("controls-v1/" + expected).encode("ascii")).hexdigest()
    receipt = canonical(dict(schema=1, parent=parent, bands=reports)) + b"\n"
    if create:
        put(controls / "prepared.json", receipt)
    require(read(controls / "prepared.json") == receipt, "projection receipt differs")
    result = [{k: v for k, v in r.items() if k != "address"} for r in reports]
    if create and not defer_completion:
        (controls / "INCOMPLETE").unlink()
    return result


def check_band(r, band):
    fields = {"present", "absent", "pairs", "active_slots", "active_companions",
              "active_pairs", "m_reads", "m_misses"}
    require(type(r) is dict and r.keys() == fields | {"name", "address"}
            and all(type(r[k]) is int and r[k] >= 0 for k in fields), "invalid band record")
    size = band.stop - band.start
    fy, fx = multiplicities(size), multiplicities(W)
    slots = r["active_slots"] + r["active_companions"]
    require(r["name"] == band.name and r["present"] + r["absent"] == len(fy)*len(fx)
            and r["m_reads"] == 2*sum(fy)*sum(fx) and r["m_misses"] <= r["m_reads"]
            and r["pairs"] == sum(1 for _ in group_pairs(band, H, W))
            and r["active_pairs"] <= r["pairs"] and r["active_pairs"] <= slots <= 2*r["active_pairs"],
            "inconsistent band record")


def replay_plan(root, after=None, expected=None):
    require(not exists(root / "INCOMPLETE"), "incomplete preparation")
    receipt = document(root / "prepared.json")
    require(receipt.keys() == {"schema", "parent", "bands"} and
            canonical(receipt.get("schema")) == b"1" and type(receipt["bands"]) is list
            and len(receipt["bands"]) == len(BANDS) and type(receipt["parent"]) is str
            and re.fullmatch("[0-9a-f]{64}", receipt["parent"]), "invalid preparation record")
    if expected is not None:
        require(re.fullmatch("[0-9a-f]{64}", expected) and
                receipt["parent"] == hashlib.sha256(("controls-v1/" + expected).encode("ascii")).hexdigest(),
                "different parent identity")
    done = {None: 0, "first": 1, "center": 2}[after]
    runtime = None
    for i, (b, r) in enumerate(zip(BANDS, receipt["bands"], strict=True)):
        check_band(r, b)
        p = root / b.name
        stamp(p, True)
        if i < done:
            before = completed(p)
            prior, _ = worker_record(p, "M", r)
            require(runtime in (None, prior), "inconsistent prefix")
            runtime = prior
            check_meta(p / "bundle", b.stop-b.start, W)
            inventory(p / "bundle", b.stop-b.start, W)
            for _ in png_rows(p / "bundle" / "image.png", b.stop-b.start, W):
                pass
            require(before == completed(p), "prior output changed")
        else:
            require({q.name for q in p.iterdir()} == {"input.zarr"}, "use fresh replay roots")
        require(r["name"] == b.name and
                r["address"] == addressed(p / "input.zarr", b.stop - b.start, W),
                "changed prepared input")
    return dict(executed=False, after=after, prefix_scores_verified=False,
                commands=commands(root, WORKER)[done:],
                coverage=layout()[done:])


def expected_meta(h, w):
    # Values here are the public file format, including its literal descriptions.
    side = dict(shape_yx=[h, w], central_depth=64, reverse_z=False, sampling_um=2.401,
                stride=128, checkpoint="hecate_2.4um.pth", precision="bf16",
                probabilities="uint8 = round(255 * probability); no min-max scaling")
    codec = dict(id="blosc", clevel=3, cname="zstd", blocksize=0, shuffle=2)
    array = dict(chunks=[1, 256, 256], compressor=codec, filters=None, dimension_separator=".",
                 fill_value=0, order="C", shape=[109, h, w], dtype="|u1", zarr_format=2)
    attrs = dict(side, spacing_um=[2.401]*3, evaluated_z_interval=[23, 85], axes=list("zyx"),
                 z_order="same as input", outside_evaluated_z="zero; not evaluated",
                 background="empty CT columns zeroed; no intensity threshold")
    return side, array, attrs


def check_meta(bundle, h, w):
    stamp(bundle, True)
    require({p.name for p in bundle.iterdir()} == {"image.png", "image.json", "volume.zarr"},
            "unexpected bundle layout")
    stamp(bundle / "image.png")
    v = bundle / "volume.zarr"
    stamp(v, True)
    side = document(bundle / "image.json")
    header, attrs = document(v / ".zarray"), document(v / ".zattrs")
    header.setdefault("dimension_separator", ".")
    require(type(header.get("compressor")) is dict, "expected compressor")
    header["compressor"].setdefault("blocksize", 0)
    require(canonical([side, header, attrs]) == canonical(expected_meta(h, w)),
            "unexpected output metadata")


def png_rows(path, h, w):
    """Accept only the stock grayscale8 Sub stream. Always consume to the end."""
    import numpy as np
    before = stamp(path)
    require(0 < before[2] <= 2*h*(w+1)+131072, "PNG size")
    inflate, pending, rows = zlib.decompressobj(), b"", 0
    with path.open("rb") as f:
        def take(n):
            raw = f.read(n)
            require(len(raw) == n, "short PNG")
            return raw

        def block():
            length, kind = struct.unpack(">I4s", take(8))
            require(length <= 1048576, "nonstock PNG chunk")
            body = take(length)
            require(int.from_bytes(take(4), "big") == zlib.crc32(kind + body), "PNG CRC")
            return kind, body

        require(take(8) == b"\x89PNG\r\n\x1a\n", "PNG signature")
        require(block() == (b"IHDR", struct.pack(">II5B", w, h, 8, 0, 0, 0, 0)), "PNG layout")
        while True:
            kind, payload = block()
            if kind == b"IEND":
                require(not payload and not f.read(1) and inflate.eof and not pending and rows == h,
                        "incomplete PNG or trailing bytes")
                break
            require(kind == b"IDAT", "unexpected PNG chunk")
            while payload:
                out = inflate.decompress(payload, 131072)
                require(not inflate.unused_data and (out or len(inflate.unconsumed_tail) < len(payload)),
                        "extra deflate member or stalled PNG")
                payload = inflate.unconsumed_tail
                buf = pending + out
                n, r = divmod(len(buf), w+1)
                pending = buf[len(buf)-r:]
                rows += n
                require(rows <= h, "excess PNG rows")
                for line in np.frombuffer(buf, dtype="u1", count=n*(w+1)).reshape(n, w+1):
                    require(line[0] == 1, "expected Sub filter")
                    yield line[1:].cumsum(dtype="u1")
    require(before == stamp(path), "PNG changed")


def counters():
    return dict(sites=0, changed=0, max_abs=0, s_nonzero=0, m_nonzero=0, unsupported=0)


def difference(report, s, m, support=None):
    import numpy as np
    a, b = int(np.count_nonzero(s)), int(np.count_nonzero(m))
    report["s_nonzero"] += a
    report["m_nonzero"] += b
    report["sites"] += s.size
    if support is not None and (a or b):
        report["unsupported"] += int(np.count_nonzero(((s | m) != 0) & ~support))
    n = int(np.count_nonzero(s != m))
    if n:
        report["changed"] += n
        report["max_abs"] = max(report["max_abs"], int(np.abs(s.astype("i2") - m).max()))
    return a + b


def png_scores(full, controls, masks):
    # Read the tall PNG once. Exhaust each local image, including trailing halos.
    rows = png_rows(full / "image.png", H, W)
    scores = {}
    next_y = 0
    for b in BANDS:
        out = scores[b.name] = counters()
        for _ in range(next_y, b.lo):
            next(rows)
        path = controls / b.name / "bundle" / "image.png"
        for y, m in enumerate(png_rows(path, b.stop - b.start, W), b.start):
            if b.lo <= y < b.hi:
                difference(out, next(rows), m, masks[b.name][y-b.lo])
        next_y = b.hi
        require(out["sites"] == W*(b.hi - b.lo), "PNG coverage")
    require(next(rows, None) is None, "unexpected PNG tail")
    return scores


def inventory(bundle, h, w):
    """Index existence independently of numeric values, one byte per logical tile."""
    import numpy as np
    path = bundle / "volume.zarr"
    before = stamp(path, True)
    seen = np.zeros((109, (h+255)//256, (w+255)//256), dtype=bool)
    total = 0
    with os.scandir(path) as entries:
        for e in entries:
            if e.name in (".zarray", ".zattrs"):
                continue
            parts = e.name.split(".")
            require(len(parts) == 3 and all(t.isascii() and t.isdecimal() and len(t) <= 3
                                             for t in parts), "bad volume key")
            index = tuple(map(int, parts))
            require(e.name == ".".join(map(str, index)) and
                    all(i < n for i, n in zip(index, seen.shape, strict=True)) and not seen[index],
                    "noncanonical or out-of-bounds key")
            size = stamp(Path(e.path))[2]
            require(16 <= size <= 65552, "invalid stored tile")
            total += size
            seen[index] = True
    require(before == stamp(path, True), "volume changed")
    return seen, total


def tile(raw, zero):
    import numpy as np
    from numcodecs import blosc
    if raw is None:
        return zero
    require(len(raw) >= 16, "short tile")
    version, codec, flags, unit, n, block, size = struct.unpack_from("<4B3I", raw)
    require(version == 2 and codec == 1 and (flags & 0xe7) in (0x84, 0x86) and
            unit == 1 and n == 65536 and 0 < block <= n and size == len(raw), "Blosc header")
    try:
        data = blosc.decompress(raw)
    except RuntimeError as exc:
        raise ValueError("Blosc decompression") from exc
    return np.frombuffer(data, dtype="u1").reshape(256, 256)


def volume_score(s_bundle, m_bundle, band, h, w, s_index=None, mask=None):
    """Only visit tiles wholly in the scored rows, clipping logical field edges."""
    import numpy as np
    from numcodecs import blosc
    blosc.set_nthreads(1)
    b = band
    require(b.start % 256 == b.lo % 256 == 0 and (b.hi % 256 == 0 or b.hi == b.stop == h),
            "scored rows must align with tiles")
    s_keys = inventory(s_bundle, h, w)[0] if s_index is None else s_index
    m_keys = inventory(m_bundle, b.stop - b.start, w)[0]
    zero = np.zeros((256, 256), dtype="u1")
    result = dict(counters(), outside=0, padding=0, encoded_changed=0, explicit_vs_fill=0,
                  tiles=0, both_implicit=0, evaluated_sites=0)
    for y, x in product(range(b.lo, b.hi, 256), range(0, w, 256)):
        ny, nx = min(256, b.hi-y), min(256, w-x)
        sy, my, col = y // 256, (y - b.start) // 256, x // 256
        result["evaluated_sites"] += 62*ny*nx
        support = None if mask is None else mask[y-b.lo:y-b.lo+ny, x:x+nx]
        for z in range(109):
            result["tiles"] += 1
            if not (s_keys[z, sy, col] or m_keys[z, my, col]):
                result["both_implicit"] += 1
                result["sites"] += ny*nx
                continue
            left = (read(s_bundle / "volume.zarr" / f"{z}.{sy}.{col}", 65552)
                    if s_keys[z, sy, col] else None)
            right = (read(m_bundle / "volume.zarr" / f"{z}.{my}.{col}", 65552)
                     if m_keys[z, my, col] else None)
            result["encoded_changed"] += left != right
            s = tile(left, zero)
            m = s if left == right else tile(right, zero)
            nonzero = difference(result, s[:ny, :nx], m[:ny, :nx], support)
            if (left is None or right is None) and not nonzero:
                result["explicit_vs_fill"] += 1
            if z < 23 or z >= 85:
                result["outside"] += nonzero
            if ny < 256 or nx < 256:
                result["padding"] += int(np.count_nonzero(s) + np.count_nonzero(m)) - nonzero
    require(result["sites"] == 109*w*(b.hi - b.lo), "volume coverage")
    return result


def worker_record(root, mode, projection=None):
    """Necessary evidence of completion. A worker record cannot attest input identity."""
    stamp(root, True)
    require(not exists(root / "INCOMPLETE"), "incomplete job")
    r = document(root / "stats.json")
    require(r.get("mode") == mode and r.get("precision") == "bf16" and
            type(r.get("batch")) is int and r["batch"] == 2, "worker settings")
    runtime = tuple(r.get(k) for k in ("device", "cuda", "torch", "numpy", "zarr"))
    require(all(type(s) is str and s.strip() for s in runtime), "runtime record")
    require(type(r.get("worker_s")) in (int, float) and r["worker_s"] > 0 and
            all(type(r.get(k)) is int and r[k] > 0 for k in ("peak_alloc", "peak_reserved")) and
            r["peak_alloc"] <= r["peak_reserved"],
            "incomplete worker record")
    counts = r.get("instrumentation")
    if mode == "S":
        slots = reads = 19090
        misses = 998
    else:
        slots = projection["present"] + projection["absent"]
        reads, misses = projection["m_reads"], projection["m_misses"]
    expected = dict(input_get_unique=slots, input_get_calls=reads, input_get_misses=misses,
                    input_get_bytes=(reads-misses)*RAW, input_set_calls=0, input_delete_calls=0)
    require(type(counts) is dict and all(type(counts.get(k, 0)) is int and counts.get(k, 0) == v
                                         for k, v in expected.items()), "read accounting")
    if mode == "S":
        require("worker_mode" not in r and all(type(r.get(k)) is int for k in
                ("total", "calls", "active", "chunk_files", "encoded_bytes")), "Rows record")
        require(r["total"] == len(starts(H))*len(starts(W)) and
                0 < r["calls"] <= math.ceil(r["total"]/2) and
                r["calls"] <= r["active"] <= min(r["total"], 2*r["calls"]), "Rows schedule")
    return runtime, r


def completed(root):
    base = stamp(root, True)
    require(not exists(root / "INCOMPLETE"), "incomplete run")
    bundle = root / "bundle"
    vol = bundle / "volume.zarr"
    return (base, stamp(root / "stats.json"), stamp(bundle, True), stamp(vol, True),
            stamp(bundle / "image.png"), stamp(bundle / "image.json"),
            stamp(vol / ".zarray"), stamp(vol / ".zattrs"))


def compare(s_root, controls, projections, masks):
    require(not exists(controls / "INCOMPLETE"), "incomplete preparation")
    roots = [s_root, *(controls / b.name for b in BANDS)]
    before = list(map(completed, roots))
    s = s_root / "bundle"
    environment, record = worker_record(s_root, "S")
    # Disjoint nominal pairs imply lower bounds on observed whole-job counters.
    rest = record["total"]//2 - sum(p["pairs"] for p in projections)
    calls = record["calls"] - sum(p["active_pairs"] for p in projections)
    active = record["active"] - sum(p["active_slots"] + p["active_companions"] for p in projections)
    require(0 <= calls <= rest and calls <= active <= 2*calls, "impossible active schedule")
    check_meta(s, H, W)
    for b, p in zip(BANDS, projections, strict=True):
        root = controls / b.name
        require(b.name == p["name"], "band order")
        runtime, _ = worker_record(root, "M", p)
        require(runtime == environment, "runtime changed")
        check_meta(root / "bundle", b.stop-b.start, W)
    keys, stored = inventory(s, H, W)
    require(int(keys.sum()) == record["chunk_files"] and stored == record["encoded_bytes"],
            "Rows storage totals")
    pngs = png_scores(s, controls, masks)
    regions, blank, failed = [], [], []
    for b, p in zip(BANDS, projections, strict=True):
        flat = pngs[b.name]
        deep = volume_score(s, controls / b.name / "bundle", b, H, W, keys, masks[b.name])
        require(flat["sites"] * 109 == deep["sites"] and
                flat["sites"] * 62 == deep["evaluated_sites"], "site totals")
        if (flat["changed"] or deep["changed"] or deep["outside"] or deep["padding"]
                or flat["unsupported"] or deep["unsupported"]):
            failed.append(b.name)
        if not p["active_slots"] or not all(r["s_nonzero"] and r["m_nonzero"] for r in (flat, deep)):
            blank.append(b.name)
        regions.append(dict(name=b.name, s_y=[b.lo, b.hi], m_y=[b.lo-b.start, b.hi-b.start],
                            support=p, png=flat, volume=deep))
    require(before == list(map(completed, roots)), "output changed during comparison")
    totals = {}
    for head in ("png", "volume"):
        totals[head] = {key: max(r[head][key] for r in regions) if key == "max_abs"
                        else sum(r[head][key] for r in regions) for key in regions[0][head]}
    status = "mismatch" if failed else "inconclusive_blank" if blank else "three_core_match"
    return dict(status=status, scope="decoded uint8 scores on the three declared cores only",
                full_volume_verified=False, runtime_execution_attested=False, png_bytes_equal=None,
                scored_rows=sum(b.hi-b.lo for b in BANDS), failed=failed, blank=blank,
                totals=totals, regions=regions)


def path_arg(value):
    if not value.strip():
        raise argparse.ArgumentTypeError("empty path")
    return Path(value)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_subparsers(dest="action")
    for action in ("prepare", "plan", "compare"):
        sub = modes.add_parser(action, allow_abbrev=False)
        if action != "plan":
            sub.add_argument("--input", required=True, type=path_arg)
        sub.add_argument("--expect-sha256", required=action != "plan")
        sub.add_argument("--out" if action == "prepare" else "--controls", required=True,
                         type=path_arg, dest="controls")
        if action == "plan":
            sub.add_argument("--after", choices=["first", "center"],
                             help="confirm successful completion through this band")
        if action == "compare":
            sub.add_argument("--s", type=path_arg, required=True, help="completed full S job root")
    argv = list(sys.argv[1:] if argv is None else argv)
    options = [v.partition("=")[0] for v in argv if v.startswith("--")]
    if len(options) != len(set(options)):
        parser.error("each option can be supplied only once")
    a = parser.parse_args(argv)
    emitted = False
    try:
        if a.action is None:
            output = dict(executed=False, coverage=layout())
        elif a.action == "plan":
            output = replay_plan(local(a.controls), a.after, a.expect_sha256)
        else:
            new = a.action == "prepare"
            source, controls = local(a.input), local(a.controls, new=new)
            separate(source, controls)
            if not new:
                s = local(a.s)
                separate(s, source, controls)
                require(not exists(controls / "INCOMPLETE"), "incomplete preparation")
                for root in (s, *(controls / b.name for b in BANDS)):
                    completed(root)
            masks = None if new else {}
            reports = project(source, a.expect_sha256, controls, new, masks, defer_completion=new)
            if new:
                output = dict(status="prepared", jobs_started=0, bands=reports)
            else:
                output = compare(s, controls, reports, masks)
        print(json.dumps(output, allow_nan=False, sort_keys=True), flush=True)
        emitted = True
        if a.action == "prepare":
            (controls / "INCOMPLETE").unlink()
        return {"mismatch": 1, "inconclusive_blank": 3}.get(output.get("status"), 0)
    except Exception as exc:  # noqa: BLE001 - redact paths and received data on every failure
        reason = str(exc) if isinstance(exc, Invalid) else type(exc).__name__
        print(json.dumps({"status": "invalid", "stage": a.action, "error": reason}),
              file=sys.stderr if emitted else sys.stdout)
        return 2


if __name__ == "__main__":
    sys.exit(main())
