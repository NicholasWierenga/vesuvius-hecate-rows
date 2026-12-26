"""Acquire only the two locked public PHerc0139 extracts. No model or inference."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import ctypes
from hashlib import sha256
import json
import os
from pathlib import Path
import threading
import time

import numpy as np
import inventory as inv
from inventory import CROPS, HOME, PREFIX, SIZE, encoded, here, require, save


def setup_crc(path):
    if path:
        crc=ctypes.CDLL(str(path.resolve())).nvme
        crc.argtypes=ctypes.c_char_p,ctypes.c_size_t
        crc.restype=ctypes.c_uint64
        call=lambda data:crc(data,len(data))
    else:
        table = []
        for i in range(256):
            for j in range(8):
                i = (i >> 1) ^ (0x9a6c9329ac4bc9b5 if i & 1 else 0)
            table.append(i)
        def call(data):
            c=(1<<64)-1
            for b in data:
                c=table[(b^c)&255] ^ (c>>8)
            return c ^ ((1<<64)-1)
    require(call(b"123456789")==0xae8b14860a799888,"CRC64/NVME implementation failed")
    return lambda data:base64.b64encode(call(data).to_bytes(8,"big")).decode("ascii")


def convert(level, b):
    if level==0:
        return b
    block=np.frombuffer(b, np.uint8).reshape(109,128,128)[13:97].astype(np.float32)
    pooled=np.rint(block.reshape(21,4,128,128).mean(axis=1)).astype(np.uint8)
    return pooled.tobytes(order="C")


def metadata(n,d):
    return encoded({"zarr_format":2,"shape":[d,128*n,128*n],"chunks":[d,128,128],
                    "dtype":"|u1","fill_value":0,"order":"C","filters":None,
                    "compressor":None,"dimension_separator":"/"})


def process(index, crc, offline=False):
    t=time.monotonic()
    jobs=[]
    for l,(y0,x0,n,d,name) in CROPS.items():
        for y in range(n):
            for x in range(n):
                k=f"{l}/0/{y0+y}/{x0+x}"
                jobs.append((l,k,name,f"0/{y}/{x}"))
    require(set(index)=={j[1] for j in jobs} and all(index.values()),"changed or sparse release")
    def worker(job):
        level,key,name,rel=job
        etag=index[key]
        raw=here("objects")/key
        log=here("objects")/(key+".json")
        dest=HOME/(name+".zarr" if offline else name+".zarr.partial")/rel
        if raw.is_file():
            b=raw.read_bytes()
            if log.is_file():
                prior=json.loads(log.read_bytes())
                check=prior["crc64nvme"]
            else:
                require(not offline,"unlogged raw cache")
                b2,check=inv.get(PREFIX+key,etag=etag,limit=SIZE)
                require(b==b2, "unlogged local mismatch")
        else:
            require(not offline, "offline cache incomplete")
            b,check=inv.get(PREFIX+key,etag=etag,limit=SIZE)
        require(len(b)==SIZE and crc(b)==check,"bad source length or CRC64/NVME")
        out=convert(level,b)
        row=dict(key=key,etag=etag,crc64nvme=check,sha256=sha256(b).hexdigest(),
                 output=name+".zarr/"+rel,output_sha256=sha256(out).hexdigest())
        if not offline:
            save(raw,b)
            save(log,encoded(row))
            save(dest,out)
        require(log.read_bytes()==encoded(row) and dest.read_bytes()==out,"local integrity failure")
        return row

    output=[]
    with ThreadPoolExecutor(max_workers=1 if offline else 3) as pool:
        for r in pool.map(worker,jobs):
            output.append(r)
            if len(output)%100==0 or len(output)==1:
                print(len(output),"of",len(jobs),"processed",round(time.monotonic()-t,1),"s",flush=True)
    if offline:
        require(here("checksums.json").read_bytes()==encoded(output), "manifest differs")
    else:
        save(here("checksums.json"),encoded(output))
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--acquire",action="store_true")
    mode.add_argument("--offline",action="store_true")
    p.add_argument("--compiled",type=Path,help="locally compiled checksum.c shared library")
    args=p.parse_args()
    start=time.monotonic()
    crc=setup_crc(args.compiled)
    initial=here("first/inventory.json")
    if not initial.exists():
        require(not args.offline,"no prior inventory")
        inv.observe("first")
    index=json.loads(initial.read_bytes())
    require(len(index)==1600 and all(index.values()),"incomplete source inventory")
    for y,x,n,d,name in CROPS.values():
        root=HOME/(name+".zarr")
        if not args.offline:
            require(not root.exists(),"output already exists")
            save(HOME/(name+".zarr.partial")/".zarray",metadata(n,d))
        else:
            require((root/".zarray").read_bytes()==metadata(n,d),"local header differs")
    output=process(index,crc,args.offline)
    if args.offline:
        observed=json.loads(here("final/inventory.json").read_bytes())
    else:
        observed=inv.observe("final")
    require(index==observed,"observed source validators changed")
    if not args.offline:
        for *_,name in CROPS.values():
            src=HOME/(name+".zarr.partial")
            dest=HOME/(name+".zarr")
            require(not dest.exists(),"destination exists")
            src.rename(dest)
    print("verified",len(output),"objects",sha256(encoded(output)).hexdigest(),
          "elapsed",round(time.monotonic()-start,2),flush=True)


if __name__=="__main__":
    main()
