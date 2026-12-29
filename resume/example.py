# SPDX-License-Identifier: MIT
"""Two process invocations, one generated paired export. No model or scan."""


_DEMO_SHAPE = (18, 347, 93)


def _demo_png(rows, path):
    """Write the fixed small example as grayscale8 with unfiltered rows."""
    from struct import pack
    import zlib
    import numpy as np

    _, h, w = _DEMO_SHAPE
    if tuple(rows.shape) != (h, w):
        raise ValueError("unexpected example map dimensions")
    raster = bytearray()
    for y, line in enumerate(rows):
        if y >= h or line.shape != (w,) or line.dtype != np.uint8:
            raise ValueError("unexpected example scanline")
        raster.append(0)
        raster.extend(line.tobytes())
    if len(raster) != (w + 1) * h:
        raise ValueError("incomplete example map")

    def chunk(key, data):
        body = key + data
        return pack(">I", len(data)) + body + pack(">I", zlib.crc32(body))

    header = pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
           + chunk(b"IDAT", zlib.compress(raster, 6)) + chunk(b"IEND", b""))
    with path.open("xb") as stream:
        if stream.write(png) != len(png):
            raise OSError("short example map write")


def _demo_registration(job, volume, window):
    """Describe identical generated work across processes without storing paths."""
    from hashlib import sha256
    from pathlib import Path
    import sys
    import zlib
    import numcodecs
    import numpy as np
    import zarr
    import hecate_rows
    import stream_core

    here = Path(__file__).resolve()
    files = [here, Path(hecate_rows.__file__), Path(stream_core.__file__)]
    files.extend(here.with_name(name) for name in
                 ("__init__.py", "engine.py", "journal.py", "replay.py", "finalize.py"))
    versions = dict(python=list(sys.version_info[:3]), byteorder=sys.byteorder,
                    zlib=zlib.ZLIB_RUNTIME_VERSION, numpy=str(np.__version__),
                    numcodecs=str(numcodecs.__version__), zarr=str(zarr.__version__))
    return dict(
        format="hecate-rows-synthetic-example-v1",
        synthetic=True, synthetic_demo=True, checkpoint_loaded=False,
        recipe="mod96-slot-bias-gray8-v1", precision="fp32",
        shape=list(job.shape), spacing_um=job.spacing, reverse_z=job.reverse,
        stride=job.step, batch=job.batch, runtime=versions,
        volume_sha256=sha256(memoryview(volume).cast("B")).hexdigest(),
        window_sha256=sha256(memoryview(window).cast("B")).hexdigest(),
        sources_sha256={p.name: sha256(p.read_bytes()).hexdigest() for p in files},
    )


def demo_case():
    """Build one invented example with a batch spanning the first commit."""
    from pathlib import Path
    from types import SimpleNamespace
    import numpy as np
    import hecate_rows
    import stream_core

    job = stream_core.Plan(_DEMO_SHAPE, 9.6, reverse=False, stride=45, batch=3)
    volume = np.fromfunction(lambda z, y, x: 12 + (9*z + 2*y + 3*x) % 96,
                             job.shape, dtype=np.uint16).astype(np.uint8)
    volume[1:17, 45:154, :] = 0   # Both unevaluated outer planes stay nonzero.
    volume[1:17, :, 8:12] = 0
    volume[5, 256:, :] = 0        # The only omitted in-range tile is 5.1.0.
    window = np.fromfunction(lambda y, x: 1 + x % 3 + y % 2,
                             (job.side, job.side), dtype=np.uint8).astype(np.float32)
    volume.flags.writeable = window.flags.writeable = False

    def evaluate(origins, raw):
        # Removing a completed companion changes both group size and slot.
        n = len(origins)
        slot = np.arange(n, dtype=np.float32)[:, None, None]
        flat = (96 + 5*n + 2*slot + raw[:, 0] % 16) * raw.any(axis=1)
        deep = (raw + slot[:, None] + 7*n) * (raw != 0)
        return flat * window / np.float32(255), deep * window / np.float32(255)

    # The ordinary schema requires a checkpoint basename. No such file is read.
    args = SimpleNamespace(checkpoint=Path("hecate_9.6um.pth"), precision="fp32")
    sidecar, attrs = hecate_rows.describe(job, args)
    return dict(job=job, volume=volume, window=window, evaluate=evaluate,
                write_png=_demo_png, sidecar=sidecar, attrs=attrs,
                registration=_demo_registration(job, volume, window))


def _example_journal(case, work, expected):
    """Reopen an existing example. Never give Journal an unbound directory."""
    from pathlib import Path
    import stat
    from stream_core import Plan
    from .journal import Journal

    job, reg = case["job"], case["registration"]
    if (job != Plan((18, 347, 93), 9.6, reverse=False, stride=45, batch=3)
            or reg.get("synthetic_demo") is not True or reg.get("checkpoint_loaded") is not False
            or case["sidecar"]["precision"] != "fp32"
            or reg != _demo_registration(job, case["volume"], case["window"])):
        raise ValueError("Expected the unchanged generated example.")
    work = Path(work)
    root = work / "rows-v1"
    if not work.is_absolute() or ".." in work.parts or work.as_posix().startswith("//"):
        raise ValueError("Use a direct absolute example location.")
    for node in (*reversed(root.parents), root, root / "identity"):
        info = node.lstat()
        marker = node.name == "identity" and node.parent == root
        valid = (stat.S_ISREG(info.st_mode) and info.st_size == 64 and info.st_nlink == 1
                 if marker else stat.S_ISDIR(info.st_mode))
        if not valid or getattr(info, "st_file_attributes", 0) & 0x400:
            raise ValueError("Expected a regular example journal and identity.")
    if [p.name for p in work.iterdir()] != ["rows-v1"]:
        raise ValueError("Unexpected example workspace contents.")
    journal = Journal(work, reg, job.shape, job.span)
    if type(expected) is not int or expected not in (256, 347) or journal.start != expected:
        raise ValueError("Unexpected example phase or checkpoint height.")
    return journal


def _expect_start(case, work, start):
    _example_journal(case, work, start)


def _verify_example(case, work, out, result, *, start=256):
    """Check the published pair and the first pixel after the saved strip."""
    from pathlib import Path
    from PIL import Image
    import zarr
    from .finalize import verify

    job = case["job"]
    journal = _example_journal(case, work, job.shape[1])
    if type(start) is not int or start not in (0, 256):
        raise ValueError("Invalid example starting row.")
    # Plan has two columns, eight rows of origins and batches of three.
    # Only the windows starting at Y 45 and 90 lie wholly inside the blank band.
    groups = list(job.groups())
    kept = [g for g in groups if any(y + job.side > start for y, _ in g)]
    total = sum(map(len, kept))
    active = [sum(y not in (45, 90) for y, _ in g) for g in kept]
    expected = dict(total=total, active=sum(active), calls=sum(bool(n) for n in active),
                    groupsSkipped=len(groups)-len(kept), windowsSkipped=sum(map(len, groups))-total)
    for report, wanted in ((result, dict(start=start, stop=347, commits=2-start//256)),
                           (result["replay"], expected)):
        if any(type(report.get(k)) is not int or report[k] != v for k, v in wanted.items()):
            raise ValueError("Unexpected example schedule.")

    out = Path(out)
    closed = verify(journal, out, job, case["sidecar"], case["attrs"])
    folder = out / "volume.zarr"
    if (closed != result["finalize"] or closed["chunk_files"] != 31
            or (folder / "5.1.0").exists()):
        raise ValueError("Unexpected example inventory.")
    # Only (225,0) covers (X=0,Y=256). Its slot is 1 in the three active
    # origins (180,29), (225,0), (225,29). Losing the first gives 111, not 118.
    # Raw native Z 1 and 16 are 53 and 92. Z 5 is intentionally absent here.
    with Image.open(out / "image.png") as png:
        pixel = png.getpixel((0, 256))
    volume = zarr.open_array(str(folder), mode="r", zarr_format=2)
    first, empty, last = (int(volume[z, 256, 0]) for z in (1, 5, 16))
    if (pixel, first, empty, last) != (96 + 5*3 + 2 + 53%16, 53 + 7*3 + 1, 0, 92 + 7*3 + 1):
        raise ValueError("Generated scores disagree at the checkpoint.")
    return dict(synthetic_demo=True, checkpoint_loaded=False, scheduled=total,
                active=expected["active"], calls=expected["calls"],
                groups_skipped=expected["groupsSkipped"], windows_skipped=expected["windowsSkipped"],
                stored_tiles=closed["chunk_files"], map_u8=pixel,
                z1_u8=first, z5_u8=empty, z16_u8=last)


def _example_wire(value):
    import json
    return (json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n").encode("ascii")


def _example_marker(path, record, *, create=False):
    """One exact, bounded receipt. Never replace an older result."""
    import stat
    expected = _example_wire(record)
    if create:
        with path.open("xb") as file:
            if file.write(expected) != len(expected):
                raise OSError("short receipt")
    info = path.lstat()
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size != len(expected)
            or getattr(info, "st_file_attributes", 0) & 0x400):
        raise ValueError("invalid receipt")
    with path.open("rb") as file:
        if file.read(len(expected) + 1) != expected:
            raise ValueError("unexpected receipt")


def _example_run(phase, root):
    from hashlib import sha256
    from .engine import _exclusive, _lock_target, _work_guard, export

    if ".." in root.parts or (root.drive and not root.is_absolute()):
        raise ValueError("use a direct local path")
    root = _lock_target(root.absolute())
    work, out = root / "journal", root / "generated-pair"
    first, last = root / "BEGIN.json", root / "FINISH.json"
    case = demo_case()
    registration = case["registration"]
    if (registration.get("synthetic") is not True or registration.get("synthetic_demo") is not True
            or registration.get("checkpoint_loaded") is not False or case["job"].shape[1] != 347):
        raise ValueError("unexpected example")

    if phase == "begin":
        root.mkdir(mode=0o700)

        class StopAfterCommit(Exception):
            pass

        def pause(height):
            if height != 256:
                raise ValueError("unexpected boundary")
            raise StopAfterCommit

        try:
            export(**case, work=work, out=out, after_commit=pause)
        except StopAfterCommit:
            pass
        else:
            raise ValueError("expected a cooperative stop")

    # Only this small exercise expects exactly one completely closed prefix.
    names = {"journal", ".hecate-rows-journal.lock", ".hecate-rows-generated-pair.lock"}
    if phase == "finish":
        names.add(first.name)
    if {item.name for item in root.iterdir()} != names:
        raise ValueError("unexpected workspace contents")
    with _exclusive(work, out):
        _work_guard(work, out)
        _expect_start(case, work, 256)
        folder = work / "rows-v1"
        closed, = (p for p in folder.iterdir() if p.name.startswith("closed-"))
        prefix = {"identity", closed.name, "strip-" + closed.name.removeprefix("closed-")}
        if {p.name for p in folder.iterdir()} != prefix:
            raise ValueError("expected just the closed first strip")
        # Include the unique strip name so identical examples cannot swap receipts.
        witness = sha256(closed.name.encode("ascii") + b"\0" + closed.read_bytes()).hexdigest()
        begin = dict(example="hecate-rows-generated-v1", phase="begin", synthetic=True,
                     checkpoint_loaded=False, committed_rows=256, pair_verified=False,
                     registration_sha256=sha256(_example_wire(registration)).hexdigest(),
                     prefix_sha256=witness)
        _example_marker(first, begin, create=phase == "begin")
    if phase == "begin":
        return begin

    result = export(**case, work=work, out=out)
    with _exclusive(work, out):
        _example_marker(first, begin)
        checks = _verify_example(case, work, out, result, start=256)
        if (result["start"], result["stop"], result["commits"]) != (256, 347, 1):
            raise ValueError("unexpected replay")
        finish = dict(begin, phase="finish", resumed_from=256, committed_rows=347,
                      pair_verified=True, checks=checks)
        _example_marker(last, finish, create=True)
    return finish


def main(argv=None):
    import argparse
    from pathlib import Path
    import sys

    parser = argparse.ArgumentParser(allow_abbrev=False,
        description="Stop and resume an invented map and depth volume. No model or scan.",
        epilog="Begin in a new directory, then finish in that same untouched directory.")
    parser.add_argument("phase", choices=("begin", "finish"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args(argv)
    try:
        from PIL import Image  # Required by the final independent readback.
        from numcodecs import blosc
        import zarr
        previous = blosc.get_nthreads()
        try:
            blosc.set_nthreads(1)
            with zarr.config.set({"async.concurrency": 1, "threading.max_workers": 1}):
                receipt = _example_run(args.phase, args.directory)
        finally:
            blosc.set_nthreads(previous)
        print(_example_wire(receipt).decode("ascii"), end="", flush=True)
        return 0
    except KeyboardInterrupt:
        print("Interrupted. Preserve this generated example.", file=sys.stderr)
        return 130
    except ImportError:
        print("Check the full source checkout and installed demo dependencies.", file=sys.stderr)
        return 1
    except Exception as error:
        hint = ("Choose an unused directory under an existing local parent." if args.phase == "begin"
                else "Use the unchanged directory from a successful begin.")
        print(f"Generated {args.phase} unconfirmed. {hint} ({type(error).__name__})", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
