"""Write a paired Hecate PNG, JSON and full-depth Zarr to a fresh local bundle."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from stream_core import Plan, block_height, run_rows

PIN = {
    "hecate.py": "c232c18a1a86cfb91257a00db13288202bb8ae33732ba26f7291a9b8adb8da59",
    "hecate_shared_output.py": "b01468876bf3c528a6c633dc358379130bb8a9686a1044084339a2a6c4d2f4ad",
    "hecate_2.4um.pth": "fa2de3827ebd247ff2d33df1b6f899ea79d5269036cf16765997c62f0e9988c7",
    "hecate_9.6um.pth": "809f4f10f7cb7afa19b4bee0f7d2ab31edd7e11b664f9f210cc9c17f22fcfe5d",
}


def check_pin(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"unexpected bytes in {path.name}")


def provider(path):
    code = path.read_bytes()
    if hashlib.sha256(code).hexdigest() != PIN[path.name]:
        raise ValueError("expected the exact pinned upstream file: " + path.name)
    spec = importlib.util.spec_from_file_location("provider_" + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    exec(compile(code, str(path), "exec"), module.__dict__)
    return module


def kernel(job, model, helper, args):
    import torch
    # Keep Torch's own CPU float32 window, normalizing before the 2-D floor.
    tap = torch.hann_window(job.side, periodic=False, dtype=torch.float32, device="cpu")
    matrix = torch.outer(tap, tap)
    matrix.div_(matrix.max()).clamp_min_(.001)
    weights = matrix.to(args.device)

    @torch.inference_mode()
    def evaluate(origins, patches):
        # The source is still uint8 here. Compute support before conversion.
        supported = torch.as_tensor(patches, device=args.device).any(dim=1)
        normalized = np.true_divide(patches, np.float32(model.divisor), dtype=np.float32)
        tensor = torch.from_numpy(normalized).unsqueeze(1).to(args.device)
        valid = supported[:, None, None, :, :].expand_as(tensor)
        with torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.precision == "bf16"):
            flat, deep = helper.shared_logits(model, tensor, valid)
            def weight(logits, mask):
                prob = torch.sigmoid(logits[:, 0].float())
                return ((prob * mask) * weights).cpu().numpy()
            return weight(flat, supported), weight(deep, supported.unsqueeze(1))
    return matrix.numpy(), evaluate


class Sink:
    """File-per-chunk v2. Omit all-fill chunks, with no read-modify-write."""
    def __init__(self, folder, job, attrs):
        from numcodecs import Blosc
        import zarr
        self.folder = folder
        self.encoder = Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE)
        array = zarr.open_array(str(folder), mode="w-", zarr_format=2, shape=job.shape,
                                chunks=(1,256,256), dtype="u1", fill_value=0,
                                compressor=self.encoder)
        meta = json.loads((folder / ".zarray").read_bytes())
        if meta.get("dimension_separator", ".") != "." or meta["order"] != "C" or meta.get("filters"):
            raise ValueError("unsupported v2 chunk layout")
        array.attrs.update(attrs)
        self.frame = np.zeros((256,256), np.uint8)
        self.n = self.size = 0

    def put(self, z, y, x, planes):
        _, h, w = planes.shape
        if h < 256 or w < 256:
            self.frame.fill(0)
        for offset, plane in enumerate(planes):
            if plane.any():
                self.frame[:h,:w] = plane
                data = self.encoder.encode(self.frame)
                name = f"{z+offset}.{y//256}.{x//256}"
                with (self.folder / name).open("xb") as output:
                    if output.write(data) != len(data):
                        raise OSError("short output")
                self.n += 1
                self.size += len(data)


class Rows:
    """Expose only the shape and iteration operations used by the upstream PNG writer."""
    def __init__(self, shape, rows):
        self.shape = shape
        self.rows = rows

    def __iter__(self):
        return self.rows


def describe(job, args):
    sidecar = dict(checkpoint=args.checkpoint.name, sampling_um=job.spacing,
                   shape_yx=list(job.shape[1:]), reverse_z=job.reverse,
                   central_depth=job.depth, precision=args.precision, stride=job.step,
                   probabilities="uint8 = round(255 * probability); no min-max scaling")
    attrs = dict(sidecar, axes=list("zyx"), spacing_um=[job.spacing]*3,
                 z_order="same as input", evaluated_z_interval=list(job.span),
                 outside_evaluated_z="zero; not evaluated",
                 background="empty CT columns zeroed; no intensity threshold")
    return sidecar, attrs


def paired(args, *, dense=False):
    if os.path.lexists(args.out) or not args.out.parent.is_dir():
        raise ValueError("use a new output directory with an existing parent")
    if args.input.resolve() in args.out.resolve().parents:
        raise ValueError("keep output separate from input")
    if args.device == "cpu" and args.precision != "fp32":
        raise ValueError("CPU requires fp32")
    runtime = provider(args.provider / "hecate.py")
    helper = provider(args.provider / "hecate_shared_output.py")
    volume = runtime.open_volume(args.input, args.array)
    job = Plan(tuple(volume.shape), args.spacing_um, args.reverse, args.stride, args.batch_size)
    if args.checkpoint.name != f"hecate_{job.nominal:.1f}um.pth":
        raise ValueError("supply the original checkpoint filename for this spacing")
    stats = {"arrays":job.payload(block_height(volume, job))}
    if dense:
        stats["arrays"]["blend"] = 4*(job.depth-2*job.margin+2)*job.shape[1]*job.shape[2]
    if sum(stats["arrays"].values()) > args.array_mib * 2**20:
        raise ValueError(f"declared array budget exceeded: {stats['arrays']}")
    check_pin(args.checkpoint, PIN[args.checkpoint.name])
    model = runtime.load_model(args.checkpoint, args.device)
    window, evaluate = kernel(job, model, helper, args)
    sidecar, attrs = describe(job, args)
    with tempfile.TemporaryDirectory(dir=args.out.parent, prefix=".pending-") as stage:
        bundle = Path(stage) / "bundle"
        bundle.mkdir()
        sink = Sink(bundle / "volume.zarr", job, attrs)
        stream = run_rows(job, volume, window, evaluate, sink.put, stats, dense=dense)
        runtime.write_png(Rows(job.shape[1:],stream), bundle / "image.png")
        if "total" not in stats:
            raise RuntimeError("incomplete output stream")
        (bundle / "image.json").write_text(json.dumps(sidecar,indent=2)+"\n", encoding="utf-8")
        if os.path.lexists(args.out):
            raise FileExistsError("destination was created during inference")
        bundle.rename(args.out)
    stats.update(chunk_files=sink.n, encoded_bytes=sink.size)
    return stats


def parser():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("provider","input","checkpoint","out"):
        p.add_argument("--"+name, required=True, type=Path)
    p.add_argument("--spacing-um", type=float, required=True)
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--stride", type=int)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--device", choices=["cuda","cpu"], default="cpu")
    p.add_argument("--precision", choices=["fp32","bf16"], default="fp32")
    p.add_argument("--array", default="0")
    p.add_argument("--array-mib", type=int, default=4096,
                   help="limit planned major CPU arrays, excludes model, codecs, OS and runtime")
    return p


if __name__ == "__main__":
    print(json.dumps(paired(parser().parse_args()), indent=2))
