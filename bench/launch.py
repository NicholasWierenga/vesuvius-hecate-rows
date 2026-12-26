import json
import os
import sys
from pathlib import Path
import subprocess
import time
import shutil

import numpy as np
import zarr
from numcodecs import blosc

from monitor import measure
from compare import compare

BASE=Path(__file__).resolve().parents[1]
ENV=os.environ.copy()
ENV.update(CUDA_VISIBLE_DEVICES="0",CUDA_CACHE_PATH=str(BASE/"temp/cache"),CUDA_MODULE_LOADING="LAZY",
           OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
           NUMEXPR_NUM_THREADS="1",PYTHONNOUSERSITE="1",PYTHONDONTWRITEBYTECODE="1",
           TORCH_HOME=str(BASE/"temp/torch"),TORCHINDUCTOR_CACHE_DIR=str(BASE/"temp/inductor"))
PYTHON=Path(ENV["HECATE_ROWS_PYTHON"]).resolve()
blosc.set_nthreads(1)
zarr.config.set({"async.concurrency":2, "threading.max_workers":2})


def write(p,d):
    with p.open("x",encoding="utf8") as f: json.dump(d,f,indent=2,allow_nan=False)


def get(path):
    return json.loads(path.read_bytes())


def source(obj,kind):
    fine=kind=="fine"
    depth,side=(64,256) if fine else (16,64)
    if obj=="main":return BASE/f"inputs/{kind}.zarr"
    path=BASE/f"trial/{obj}-{kind}.zarr"
    if path.exists():return path
    if obj=="edge":
        dim=(depth+3,side+1,2*side+1)
        raw=np.random.default_rng(1729).integers(0,256,size=dim,dtype=np.uint8)
        raw[:,:,:side]=0
        raw[:,::2,-3:]=0
    elif obj=="blank":
        raw=np.zeros((depth+1,side-3,side-7),np.uint8)
    elif obj=="small":
        arr=zarr.open_array(str(source("main",kind)),mode="r")
        center=arr.shape[-1]//2
        raw=arr[:,center-256:center+256,center-256:center+256]
    else:raise ValueError(obj)
    arr=zarr.open_array(str(path),mode="w-",zarr_format=2,shape=raw.shape,dtype="u1",
                        chunks=(len(raw),128,128),compressor=None)
    arr[:]=raw
    return path


def execute(group,kind,reverse,mode,rep=0,base=None):
    name=f"{group}-{kind}-{int(reverse)}-{mode}{rep}"
    root=BASE/"runs"/name
    if root.exists():raise FileExistsError(name)
    src=source(group,kind)
    if not src.exists():raise RuntimeError("input not ready")
    root.mkdir()
    free=shutil.disk_usage(root).free
    if free<12*2**30:raise RuntimeError("low free space")
    fine=kind=="fine"
    pitch="2.399" if fine else "9.596"
    batch="2" if fine else "8"
    precision="fp32" if group=="blank" else "bf16"
    cmd=[PYTHON,"-B","-u",BASE/"bench/worker.py",mode,src,root/"bundle",pitch,
         str(int(reverse)),batch,precision,root/"stats.json"]
    print("START",name,time.strftime("%H:%M:%S",time.gmtime()),flush=True)
    res=measure(cmd,root,root/"tmp",root/"log.txt",ENV)
    write(root/"monitor.json",res)
    if res["exit"] or not (root/"stats.json").exists():
        raise RuntimeError("operator failure "+name)
    rec=get(root/"stats.json")
    if rec["peak_reserved"] > 12*2**30:
        raise RuntimeError("VRAM guard")
    bytes_out = sum(p.stat().st_size for p in (root/"bundle").rglob("*") if p.is_file())
    print("FINISH",name,round(res["seconds"],3),res["scratch_bytes"],rec["peak_reserved"],
          rec["instrumentation"],"out",bytes_out,flush=True)
    if base:
        parity=compare(base/"bundle",root/"bundle")
        write(root/"compare.json",parity)
        print("PARITY",name,parity["ok"],parity["file_digest_mismatches"],parity["nonempty_arrays"],flush=True)
        if not parity["ok"]:raise RuntimeError("parity failed "+name)
    return root


def group(case,kind,rev,modes,index=0):
    ref=None
    for mode in modes:
        trial=execute(case,kind,rev,mode,index,ref)
        if ref is None:ref=trial


if __name__=="__main__":
    for s in sys.argv[1:]:
        case,kind,r,modes,n=s.split(",")
        group(case,kind,bool(int(r)),modes,int(n))
