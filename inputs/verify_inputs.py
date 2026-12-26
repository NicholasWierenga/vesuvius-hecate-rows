"""Offline independent check of the prepared volume bytes. No data or per-object hashes printed."""
from collections import Counter
import hashlib
import json
import time
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np


ROOT = Path(__file__).resolve().parent
CACHE = ROOT/"capture"
PREFIX = "PHerc0139/segments/20250108000004-w029_2025010827/surface-volumes/2.399um-0.22m-78keV-volume-20260102150214.zarr/"
HEADER = {
    ".zgroup": "2b31f1f542fb152b20ff3afe0da0ed76e15b34cd4320854e2d1e6d8671b29d85",
    ".zattrs": "bf3fdea7007ac609e4ac21107cfbe4f9480ac240aacf59e21ee3eb8641fe30aa",
    "0/.zarray": "bf9a382bca072d7926decce09ebcd76be0989bb8ee624cfed394daf0e85e81f6",
    "2/.zarray": "9a06b945d8dcd909de238b88ef43a2ba060d79dc2e939cd3b0e2344e9ef7b61c",
}


def require(check, reason):
    if not check:
        raise ValueError(reason)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def listing(tag, level, row):
    r = ET.fromstring((CACHE / tag / f"{level}_{row}.xml").read_bytes())
    prefix = PREFIX + f"{level}/0/{row}/"
    require(r.findtext("{*}Prefix") == prefix and r.findtext("{*}IsTruncated") == "false"
            and r.findtext("{*}Name")=="vesuvius-challenge-open-data", "incomplete listing")
    objs = r.findall("{*}Contents")
    require(len(objs) == int(r.findtext("{*}KeyCount")), "count mismatch")
    result = {}
    for obj in objs:
        key = obj.findtext("{*}Key")
        require(key.startswith(prefix) and key not in result and
                obj.findtext("{*}Size")=="1785856" and obj.findtext("{*}ChecksumType")=="FULL_OBJECT"
                and obj.findtext("{*}ChecksumAlgorithm")=="CRC64NVME", "invalid listing entry")
        result[key] = obj.findtext("{*}ETag")
    return result


def independent_pool(b):
    # Four-plane sums fit exactly in uint16. Round the quotient to nearest,
    # including a one-unit increment for odd quotients at a half-integer.
    x = np.frombuffer(b, dtype=np.uint8).reshape(109,128,128)
    sums = sum(x[z:z+84:4].astype(np.uint16) for z in range(13,17))
    q, rem = np.divmod(sums,4)
    return (q + ((rem==3) | ((rem==2) & ((q&1)!=0)))).astype(np.uint8).tobytes()


def verify():
    start=time.monotonic()
    for tag in ("first","final"):
        for name, expected in HEADER.items():
            require(digest((CACHE/tag/name).read_bytes())==expected, "unmatched public header")
    doc = (CACHE/"checksums.json").read_bytes()
    all_rows = json.loads(doc)
    index = {r["key"]:r for r in all_rows}
    require(len(all_rows)==len(index)==1600, "missing or duplicate key")
    first=json.loads((CACHE/"first"/"inventory.json").read_bytes())
    last=json.loads((CACHE/"final"/"inventory.json").read_bytes())
    require(first==last and set(first)==set(index),"source inventory discrepancy")
    summary={"catalog_sha256":digest(doc)}
    for name,level,h,w,depth,n in (("fine",0,28080,28880,109,32),("coarse",2,7020,7220,21,24)):
        out=ROOT/(name+".zarr")
        meta=(out/".zarray").read_bytes()
        require(json.loads(meta)==dict(shape=[depth,n*128,n*128],chunks=[depth,128,128],
                 zarr_format=2,dimension_separator="/",fill_value=0,dtype="|u1",order="C",
                 filters=None,compressor=None), "unexpected local format")
        expected={".zarray"}
        sent=produced=0
        a=(h//2//128)-(n//2)
        b=(w//2//128)-(n//2)
        aggregate=hashlib.sha256(meta)
        for i in range(n):
            r0=listing("first",level,i+a)
            r1=listing("final",level,i+a)
            require(r0==r1,"unrelated row keys or validators changed")
            for j in range(n):
                k=f"{level}/0/{a+i}/{b+j}"
                rel=f"0/{i}/{j}"
                row=index[k]
                require(row["output"]==name+".zarr/"+rel and
                        row["etag"]==r0[PREFIX+k]==first[k], "wrong key mapping")
                data=(CACHE/"objects"/k).read_bytes()
                require(len(data)==1785856 and digest(data)==row["sha256"],"bad raw cache")
                converted=(out/rel).read_bytes()
                require(len(converted)==depth*128*128 and digest(converted)==row["output_sha256"]
                        and converted==(data if level==0 else independent_pool(data)),
                        "wrong output bytes or mean rounding")
                expected.add(rel)
                sent+=len(data)
                produced+=len(converted)
                aggregate.update(converted)
        actual={p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}
        require(actual==expected, "unexpected file set")
        summary[name]=dict(objects=n*n,source_body_bytes=sent,output_body_bytes=produced,
                           header_bytes=len(meta),header_then_numeric_chunk_sha256=aggregate.hexdigest())
    summary["independent_seconds"]=round(time.monotonic()-start,3)
    summary["reserved_requests"]=len((ROOT/"requests.jsonl").read_text().splitlines())
    summary["reserved_bytes"]=sum(json.loads(x)["reserve"] for x in (ROOT/"requests.jsonl").read_text().splitlines())
    summary["successful_body_bytes"]=sum(json.loads(x)["n"] for x in (ROOT/"received.jsonl").read_text().splitlines())
    return summary


if __name__=="__main__":
    print(json.dumps(verify(),indent=2))
