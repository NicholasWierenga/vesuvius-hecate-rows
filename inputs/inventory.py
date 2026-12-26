"""Pinned, anonymous PHerc0139 w029 metadata and conditional request helpers."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
from threading import Lock, local
import time
from xml.etree import ElementTree as ET
import requests

HOME = Path(__file__).resolve().parent
URL = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
PREFIX = "PHerc0139/segments/20250108000004-w029_2025010827/surface-volumes/2.399um-0.22m-78keV-volume-20260102150214.zarr/"
HEADERS = {
    ".zgroup": "2b31f1f542fb152b20ff3afe0da0ed76e15b34cd4320854e2d1e6d8671b29d85",
    ".zattrs": "bf3fdea7007ac609e4ac21107cfbe4f9480ac240aacf59e21ee3eb8641fe30aa",
    "0/.zarray": "bf9a382bca072d7926decce09ebcd76be0989bb8ee624cfed394daf0e85e81f6",
    "2/.zarray": "9a06b945d8dcd909de238b88ef43a2ba060d79dc2e939cd3b0e2344e9ef7b61c",
}
# level: y first, x first, side in chunks, output depth, name
CROPS = {0: (93,96,32,109,"fine"), 2: (15,16,24,21,"coarse")}
SIZE = 109*128*128
MAX = (4*2**30) - (128*2**20)  # leave room for request/response headers and transport overhead
REQLOG = HOME/"requests.jsonl"
DATA = HOME/"capture"
HTTP = local()
GATE = Lock()
RESERVED = sum(json.loads(x)["reserve"] for x in REQLOG.read_text().splitlines()) if REQLOG.exists() else 0


def require(test, message):
    if not test:
        raise ValueError(message)


def here(key):
    return DATA / key


def save(path, b):
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        require(path.read_bytes() == b, "conflicting retained file")
        return
    temp = path.with_name(path.name + ".writing")
    with temp.open("xb") as f:
        f.write(b)
    temp.rename(path)


def encoded(obj):
    return (json.dumps(obj,sort_keys=True,indent=1)+"\n").encode()


def get(path, *, prefix=None, etag=None, limit=65536):
    global RESERVED
    if not hasattr(HTTP, "session"):
        s = HTTP.session = requests.Session()
        s.trust_env=False
    s=HTTP.session
    headers={"Accept-Encoding":"identity"}
    if etag:
        headers.update({"If-Match":etag, "x-amz-checksum-mode":"ENABLED"})
    params={"list-type":"2","max-keys":"250","prefix":prefix} if prefix else None
    for attempt in range(3):
        with GATE:
            require(RESERVED + limit <= MAX, "cumulative body cap")
            RESERVED += limit
            with REQLOG.open("a",encoding="ascii") as f:
                print(json.dumps(dict(reserve=limit,path=path or prefix,attempt=attempt)),file=f)
        try:
            s.cookies.clear()
            with s.get(URL+path, params=params,headers=headers,stream=True,allow_redirects=False,
                       timeout=(10,35)) as r:
                if r.status_code in (429,500,502,503,504):
                    raise requests.Timeout("server requested retry")
                require(r.status_code==200, f"unexpected HTTP {r.status_code} {path or prefix}")
                hd = r.headers
                require(hd.get('Content-Encoding','identity')=='identity', "unexpected encoding")
                if etag:
                    require(hd.get("ETag")==etag and hd.get("Content-Length")==str(SIZE) and
                            hd.get('x-amz-checksum-type')=='FULL_OBJECT' and
                            hd.get('x-amz-checksum-crc64nvme'),"wrong object validators")
                data = bytearray()
                for block in r.iter_content(chunk_size=65536):
                    require(len(data)+len(block)<=limit,"excess response")
                    data.extend(block)
                require(len(data)==int(hd.get("Content-Length",len(data))),"short body")
                with GATE:
                    with (HOME/"received.jsonl").open("a", encoding="ascii") as log:
                        print(json.dumps(dict(path=path or prefix, n=len(data), date=hd.get('Date'))),file=log)
                return bytes(data), hd.get('x-amz-checksum-crc64nvme')
        except requests.RequestException:
            if attempt==2:
                raise
            time.sleep(2**(attempt+1))


def listing(zy):
    level,y=zy
    r,c,n,_,_=CROPS[level]
    prefix=PREFIX+f"{level}/0/{y}/"
    b,_=get("",prefix=prefix,limit=145000)
    require(b'<!' not in b and b'\0' not in b, "unsafe XML")
    xml=ET.fromstring(b)
    require(xml.tag=='{http://s3.amazonaws.com/doc/2006-03-01/}ListBucketResult',"unexpected listing")
    tags=[e.tag.split('}')[-1] for e in xml]
    entries=xml.findall("{*}Contents")
    expected={"Name":"vesuvius-challenge-open-data","Prefix":prefix,"IsTruncated":"false",
              "MaxKeys":"250","KeyCount":str(len(entries))}
    require(set(tags)<=set(expected)|{"Contents"} and all(
        tags.count(k)==1 and xml.findtext("{*}"+k)==v for k,v in expected.items()), "partial listing")
    xs={}
    for obj in entries:
        key=obj.findtext("{*}Key")
        x=int(key.removeprefix(prefix))
        e=obj.findtext("{*}ETag")
        require(key==prefix+str(x) and x>=0 and x not in xs and re.fullmatch('"[0-9a-f]{32}"',e)
                and obj.findtext("{*}Size")==str(SIZE) and obj.findtext("{*}ChecksumType")=="FULL_OBJECT"
                and obj.findtext("{*}ChecksumAlgorithm")=="CRC64NVME","bad source entry")
        xs[x]=e
    return b,{f"{level}/0/{y}/{x}":xs.get(x) for x in range(c,c+n)}


def observe(tag):
    folder=here(tag)
    for name, h in HEADERS.items():
        b,_=get(PREFIX+name)
        require(hashlib.sha256(b).hexdigest()==h, "changed release header")
        save(folder/name,b)
    zys=[(l,y) for l,(y0,_,n,_,_) in CROPS.items() for y in range(y0,y0+n)]
    with ThreadPoolExecutor(max_workers=3) as pool:
        index = {}
        for (l,y),(raw,entries) in zip(zys,pool.map(listing,zys)):
            save(folder/f"{l}_{y}.xml",raw)
            index.update(entries)
    require(len(index)==1600,"wrong number of selected objects")
    save(folder/"inventory.json",encoded(index))
    print(tag,len(index),'selected',sum(v is not None for v in index.values()),'present',flush=True)
    return index


if __name__=="__main__":
    observe("first")
