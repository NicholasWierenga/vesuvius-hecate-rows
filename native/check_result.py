"""Read back the newly written pair. Only for a trusted local worker and one writer."""
import importlib.util
import json
import os
import re
import struct
import time

SHAPE = (109, 14682, 21231)
SPAN = (23, 85)


def require(ok, name):
    if not ok:
        raise ValueError("Output validation failed: " + name)


def counters(s, method):
    require(method in ("S", "C"), "unknown method")
    require(type(s.get("worker_s")) in (int, float) and s["worker_s"] > 0
            and all(isinstance(s.get(k), str) and s[k].strip()
                    for k in ("device", "cuda", "torch", "numpy", "zarr")), "runtime record")
    require(method != "S" or "worker_mode" not in s, "unexpected wrapper")
    expected = dict(mode=method, precision="bf16", batch=2, stripes_read=115,
                    evaluated_chunks=298468, total=18810)
    if method == "C":
        expected.update(worker_mode="S", carry_tail_rows=128)
    for k, value in expected.items():
        require(type(s.get(k)) is type(value) and s[k] == value, k)
    for k in ("calls", "active", "peak_alloc", "peak_reserved", "chunk_files", "encoded_bytes"):
        require(type(s.get(k)) is int and s[k] > 0, k)
    require(s["active"] <= 18810 and s["active"] <= 2*s["calls"] and
            s["calls"] <= min(9405, s["active"]), "batch activity")
    require(s["peak_alloc"] <= s["peak_reserved"] <= 12 * 2**30, "CUDA peak")
    require(s["chunk_files"] <= 298468, "stored tile count")
    w = SHAPE[2]
    blend = 4*64*(384 if method == "C" else 256)*w
    pending = 256*w + 62*256**2 if method == "C" else 63*256*w
    arrays = dict(blend=blend, pending=pending, input=64*510*w,
                  batch_buffers=2*256**2*644, quantize=64*256**2*6)
    require(json.dumps(s["arrays"], sort_keys=True) == json.dumps(arrays, sort_keys=True)
            and type(s["accumulator_bytes"]) is type(s["pending_bytes"]) is int
            and s["accumulator_bytes"] == blend and s["pending_bytes"] == pending, "array plan")
    if method == "C":
        png, tile = 256*w, 62*256**2
        for k, value in dict(floats=blend, png=png, tile=tile,
                             carry_png_bytes=png, carry_tile_bytes=tile).items():
            require(type(s.get(k)) is int and s[k] == value, k)
    io = s["instrumentation"]
    for k, value in dict(input_get_calls=19090, input_get_unique=19090, input_get_misses=998,
                         input_get_bytes=32309706752).items():
        require(type(io.get(k)) is int and io[k] == value, k)
    require(not any(v for k,v in io.items() if k.startswith(("output_", "input_set", "input_delete"))
                    or k == "blend_mapped_bytes"), "unexpected store operation")


def source_mask(src, shape, guard, stored=18092):
    """Postflight only. Read exactly the model's 64 raw uint8 planes per stored key."""
    import numpy as np
    _, h, w = shape
    mask = np.zeros((h, w), dtype=bool)
    count = 0
    for y in range(0, h, 128):
        guard()
        for x in range(0, w, 128):
            path = src / "0" / str(y//128) / str(x//128)
            try:
                stream = path.open("rb", buffering=0)
            except FileNotFoundError:
                continue  # omissions were authenticated by the preflight
            with stream:
                stream.seek(22*128*128)
                buf = stream.read(64*128*128)
            require(len(buf) == 64*128*128, "short input support")
            region = mask[y:y+128, x:x+128]
            extent = np.frombuffer(buf, "u1").reshape(64,128,128).any(axis=0)
            region[:] = extent[:region.shape[0], :region.shape[1]]
            count += 1
    require(count == stored, "source changed")
    return mask


def activity(mask):
    def origins(n):
        return [min(t, n-256) for t in range(0, n-256+128, 128)]
    h, w = mask.shape
    active = [bool(mask[y:y+256, x:x+256].any()) for y in origins(h) for x in origins(w)]
    return sum(active), sum(any(active[i:i+2]) for i in range(0, len(active), 2))


def on_support(block, mask):
    h, w = mask.shape
    require(not block[:h, :w][~mask].any(), "nonzero outside input support")


def tiles(folder, shape, span, read_tile, guard, mask=None):
    _, h, w = shape
    stored = encoded = 0
    for path in folder.iterdir():
        if path.name in (".zarray", ".zattrs"):
            continue
        if stored % 512 == 0:
            guard()
        require(re.fullmatch(r"(?:(?:0|[1-9][0-9]*)\.){2}(?:0|[1-9][0-9]*)", path.name)
                and not path.is_symlink() and path.is_file(), "tile key")
        z, y, x = map(int, path.name.split("."))
        require(span[0] <= z < span[1] and y*256 < h and x*256 < w, "unscored or exterior key")
        block, _, size = read_tile(path)
        require(size and block.any(), "empty or missing stored tile")
        require(not block[h-y*256:, :].any() and not block[:, w-x*256:].any(), "edge padding")
        if mask is not None:
            on_support(block, mask[y*256:(y+1)*256, x*256:(x+1)*256])
        stored += 1
        encoded += size
    return stored, encoded


def png(path, mask):
    import numpy as np
    # Avoid altering Pillow's process-wide limits. Admit only the fixed writer's L8 dimensions.
    from PIL.PngImagePlugin import PngImageFile
    _, h, w = SHAPE
    with path.open("rb") as stream:
        require(stream.read(29) == b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR"
                + struct.pack(">IIBBBBB", w,h,8,0,0,0,0), "PNG header")
        stream.seek(0)
        with PngImageFile(stream) as probe:
            require(probe.n_frames == 1 and "transparency" not in probe.info, "PNG frame")
            probe.verify()
    with PngImageFile(path) as image:
        image.load()
        require(image.mode == "L" and image.getbbox() is not None, "empty map")
        for y in range(0, h, 128):
            with image.crop((0,y,w,min(h,y+128))) as strip:
                on_support(np.asarray(strip), mask[y:y+128])


def check(root, dest, method, src):
    from job_guard import headroom
    from numcodecs import blosc
    start = time.monotonic()

    def guard():
        require(time.monotonic() - start <= 1800, "verification deadline")
        headroom(dest)

    guard()
    blosc.set_nthreads(1)
    spec = importlib.util.spec_from_file_location("_native_compare", root/"bench/compare.py")
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    stats = reader.document(dest/"stats.json")
    counters(stats, method)
    bundle = dest/"bundle"
    require(not bundle.is_symlink() and not os.path.isjunction(bundle)
            and {f.name for f in bundle.iterdir()} == {"image.json","image.png","volume.zarr"}
            and not (bundle/"image.png").is_symlink(), "bundle")
    (side, _, attrs), shape, span, count = reader.profile(bundle)
    expected = dict(checkpoint="hecate_2.4um.pth", sampling_um=2.401, shape_yx=list(SHAPE[1:]),
                    reverse_z=False, central_depth=64, precision="bf16", stride=128,
                    probabilities="uint8 = round(255 * probability); no min-max scaling")
    volume = dict(expected, axes=list("zyx"), spacing_um=[2.401]*3, z_order="same as input",
                  evaluated_z_interval=list(SPAN), outside_evaluated_z="zero; not evaluated",
                  background="empty CT columns zeroed; no intensity threshold")
    require(shape == SHAPE and span == SPAN and reader.canonical(side) == reader.canonical(expected)
            and reader.canonical(attrs) == reader.canonical(volume), "paired metadata")
    guard()
    mask = source_mask(src, shape, guard)
    require(activity(mask) == (stats["active"], stats["calls"]), "support and batch schedule")
    png(bundle/"image.png", mask)
    stored, size = tiles(bundle/"volume.zarr", shape, span, reader.read_tile, guard, mask)
    guard()
    require(stored == count == stats["chunk_files"] and size == stats["encoded_bytes"], "tile writes")
    return {k:stats[k] for k in ("active","calls","chunk_files","encoded_bytes")}
