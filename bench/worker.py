"""Single trusted offline trial. Upstream main() is called without source modifications."""
import argparse
import collections
import json
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import numpy as np
import torch
import zarr
from numcodecs import blosc
from zarr.storage import LocalStore
import hecate_rows as adapter

PR_SHA = "d02029db394ab4a912ecd9433dbd76e86a812cfc65eb28890f979bc381310ca2"
RE = re.compile(r"^[0-9]+[./][0-9]+[./][0-9]+$")
COUNTS = collections.Counter()
FIRST = {}
OPS = collections.Counter()


def instrument():
    # All benchmark stores are flat local arrays. Count successful payloads
    # and misses separately, including partial writes to edge chunks.
    def intercept(name):
        original = getattr(LocalStore,name)
        async def wrapper(self, key, *args, **kwargs):
            result = await original(self, key, *args, **kwargs)
            if RE.fullmatch(key):
                label = ("input" if Path(self.root) == INPUT else "output") + "_" + name
                OPS[(label,key)] += 1
                buf = result if name=="get" else (args[0] if args else kwargs.get("value"))
                if buf is not None:
                    COUNTS[label+"_bytes"] += len(buf)
                elif name=="get":
                    COUNTS[label+"_misses"] += 1
            return result
        setattr(LocalStore,name,wrapper)
    for method in ("get","set","delete"):
        intercept(method)
    orig = np.memmap.__new__
    def mapped(cls, *args, **kwargs):
        arr = orig(cls, *args, **kwargs)
        if getattr(arr,"mode","") == "w+":
            COUNTS["blend_mapped_bytes"] += arr.nbytes
        return arr
    np.memmap.__new__ = mapped


def main():
    global INPUT
    mode, raw, target, spacing, rev, batch, prec, records = sys.argv[1:]
    INPUT = Path(raw).resolve()
    out = Path(target).resolve()
    if os.path.lexists(out):
        raise FileExistsError("use new bundle")
    ck = "hecate_" + ("2.4" if float(spacing) < 6 else "9.6") + "um.pth"
    weight = HERE/"weights"/ck
    provider = HERE/"ref/main"
    helper = HERE/"ref/pr/hecate_shared_output.py"
    if mode not in "PSDM" or len(mode)!=1:
        raise ValueError(mode)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(.67, 0)
    if torch.cuda.mem_get_info()[0] < 12*2**30:
        raise SystemExit("insufficient free VRAM")
    blosc.set_nthreads(1)
    zarr.config.set({"async.concurrency":2, "threading.max_workers":2})
    instrument()
    start = time.perf_counter()
    opts = ["--input",str(INPUT),"--checkpoint",str(weight),"--spacing-um",spacing,
            "--device","cuda","--batch-size",batch,"--precision",prec]
    if rev=="1":
        opts.append("--reverse")
    if mode in ("M","P"):
        adapter.check_pin(weight,adapter.PIN[ck])
        src = HERE/"ref/pr/hecate.py" if mode=="P" else provider/"hecate.py"
        adapter.check_pin(src, PR_SHA if mode=="P" else adapter.PIN["hecate.py"])
        if mode=="P":
            mod = adapter.provider(helper)
            sys.modules["hecate_shared_output"] = mod
        out.mkdir()
        sys.argv = [str(src),*opts,"--output",str(out/"image.png"),"--output-3d",str(out/"volume.zarr")]
        ns = {"__name__":"__main__", "__file__":str(src)}
        exec(compile(src.read_bytes(),str(src),"exec"),ns)
        stats = {}
    else:
        # Both inputs are already checked by the adapter and imported by hash.
        args = adapter.parser().parse_args([*opts,"--out",str(out),"--provider",str(provider),
                                           "--array-mib","8192"])
        stats = adapter.paired(args, dense=mode=="D")
    torch.cuda.synchronize()
    stats.update(worker_s=time.perf_counter()-start, peak_alloc=torch.cuda.max_memory_allocated(),
                 peak_reserved=torch.cuda.max_memory_reserved(), cuda=torch.version.cuda,
                 torch=torch.__version__, numpy=np.__version__, zarr=zarr.__version__,
                 device=torch.cuda.get_device_name(), mode=mode, batch=int(batch), precision=prec)
    for (name,k), num in OPS.items():
        COUNTS[name+"_calls"] += num
        COUNTS[name+"_unique"] += 1
    stats["instrumentation"] = dict(COUNTS)
    with Path(records).open("x") as f:
        json.dump(stats, f, indent=2)


if __name__=="__main__":
    main()
