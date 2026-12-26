"""Supplemental CPU control. Run python -B design/carry.py with NumPy, numcodecs, Pillow.

All inputs and output codecs in this check are in memory. The locked large
shapes are used for size arithmetic only. No provider, checkpoint or CT needed.
"""
from collections import Counter
from io import BytesIO
from itertools import product
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stream_core import Plan, Reader, quantized, run_rows

T = 256


def tail(job):
    """Max spill from any origin strictly before an internal stripe boundary."""
    h = job.shape[1]
    t = max(0, h-job.side)
    return max((job.side - b + (t if t < b else (b-1)//job.step*job.step)
                for b in range(T,h,T)), default=0)


def sizes(job):
    _,h,w = job.shape
    e = job.depth - 2*job.margin
    return dict(tail=tail(job),
                floats=4*(e+2)*min(h,T+tail(job))*w,
                png=min(h,T)*w,
                tile=e*min(h,T)*min(w,T),
                candidate_floats=4*(e+2)*min(h,job.side)*w,
                candidate_pending=(e+1)*min(h,T)*w)


def carry_rows(job, volume, window, evaluate, write3, stats):
    """Yield uint8 rows, calling the synchronous ZYX sink once per XY tile."""
    _,h,w = job.shape
    d,p = job.depth,job.side
    z0,z1 = job.span
    extra = tail(job)
    sums = np.zeros((z1-z0+2,min(h,T+extra),w), np.float32)
    png = np.empty((min(h,T),w), np.uint8)
    tile = np.empty((z1-z0,min(h,T),min(w,T)), np.uint8)
    buffer = np.empty((job.batch,d,p,p), np.uint8)
    reader = Reader(job, volume)
    base = 0

    def retire():
        nonlocal base
        n = min(T, h-base)
        for left in range(0,w,T):
            right = min(w,left+T)
            view = sums[:,:n,left:right]
            if not (view[0]>0).all():
                raise ValueError("uncovered pixel")
            out = tile[:,:n,:right-left]
            quantized(view[1], view[0], png[:n,left:right])
            quantized(view[2:], view[0], out)
            write3(z0,base,left,out[::-1] if job.reverse else out)
        for r in png[:n]:
            yield r.copy()
        base += n
        if base < h:
            # Bounds are disjoint since extra < T. Unused tail rows contain zeros.
            if extra:
                sums[:,:extra] = sums[:,T:T+extra]
            sums[:,extra:] = 0

    for group in job.groups():
        active = []
        lookup = {}
        for pos in group:
            raw = buffer[len(active)]
            if min(h,w)<p:
                raw.fill(0)
            if reader.copy(*pos,raw):
                lookup[pos] = len(active)
                active.append(pos)
        if active:
            flat,deep = evaluate(tuple(active), buffer[:len(active)])
        for y,x in group:
            while y >= base+T:
                yield from retire()
            ny,nx = min(h-y,p), min(w-x,p)
            region = sums[:,y-base:y-base+ny,x:x+nx]
            region[0] += window[:ny,:nx]
            if (y,x) in lookup:
                i = lookup[y,x]
                region[1] += flat[i,:ny,:nx]
                region[2:] += deep[i,job.margin:d-job.margin,:ny,:nx]
        if active:
            del flat,deep
    while base < h:
        yield from retire()
    stats.update(floats=sums.nbytes,png=png.nbytes,tile=tile.nbytes)


def keys(start, stop, size):
    return product(*(range(a//c,(b-1)//c+1) for a,b,c in zip(start,stop,size)))


class Source:
    dtype = np.dtype("u1")
    chunks = (7, 91, 125)

    def __init__(self, job, blank):
        self.shape = job.shape
        self.job = job
        self.blank = blank
        self.read = Counter()

    def __getitem__(self, box):
        lo,hi,_ = zip(*(s.indices(n) for s,n in zip(box,self.shape)))
        self.read.update(keys(lo,hi,self.chunks))
        z,y,x = (np.arange(a,b).astype(np.uint8) for a,b in zip(lo,hi))
        v = z[:,None,None]*19 + y[None,:,None]*5 + x[None,None,:]*13
        v[:,:max(0,self.job.side-lo[1]),:self.job.side] = 0
        if self.blank:
            v.fill(0)
        return v


def replay(job, runner, blank=False):
    from numcodecs import Blosc
    from PIL import Image

    codec = Blosc(cname="zstd",clevel=3,shuffle=Blosc.BITSHUFFLE)
    source = Source(job,blank)
    _,h,w = job.shape
    p = job.side
    scale = np.linspace(.125,.96,p,dtype=np.float32)
    window = scale[:,None] * scale[None,::-1]
    calls = []
    def evaluate(origins, raw):
        calls.append(origins)
        support = raw.any(1)*window
        v = raw.astype(np.float32)
        v *= np.float32(1/384)
        for index,(y,x) in enumerate(origins):
            v[index] += np.float32((5*y+11*x)%41/192)
        return (v[:,0]+v[:,-1])*np.float32(.5)*support, v*support[:,None]

    decoded = np.zeros(job.shape,np.uint8)
    touched = Counter()
    files = encoded = 0
    def put(z,y,x,slab):
        nonlocal files, encoded
        count,ny,nx = slab.shape
        assert (z,z+count)==job.span and not y%T and not x%T
        assert (ny,nx)==(min(T,h-y),min(T,w-x)) and slab.dtype==np.uint8
        for dz,plane in enumerate(slab):
            touched[z+dz,y//T,x//T] += 1
            if not plane.any():
                continue
            block = np.zeros((T,T),np.uint8)
            block[:ny,:nx] = plane
            body = codec.encode(block)
            value = np.frombuffer(codec.decode(body),np.uint8).reshape(T,T)[:ny,:nx]
            assert np.array_equal(value,plane)
            decoded[z+dz,y:y+ny,x:x+nx] = value
            files += 1
            encoded += len(body)

    stats = {}
    raster = np.stack(list(runner(job,source,window,evaluate,put,stats)))
    assert raster.shape==(h,w) and raster.dtype==np.uint8
    stream = BytesIO()
    Image.fromarray(raster).save(stream,format="PNG",compress_level=9)
    with Image.open(BytesIO(stream.getvalue())) as img:
        array = np.array(img)
    assert np.array_equal(array,raster)
    counts = sizes(job)
    if runner is carry_rows:
        assert all(stats[k]==counts[k] for k in ("floats","png","tile"))
    else:
        assert counts["candidate_floats"]==stats["accumulator_bytes"]
        assert counts["candidate_pending"]==stats["pending_bytes"]
    a,b = job.span
    assert touched==Counter(keys((a,0,0),(b,h,w),(1,T,T)))
    assert source.read==Counter(keys((job.begin,0,0),(job.begin+job.depth,h,w),source.chunks))
    assert bool(calls) != blank
    report = (len(source.read),len(touched),files,encoded,len(stream.getvalue()),len(calls))
    return array,decoded,calls,report


def main():
    from numcodecs import blosc
    blosc.set_nthreads(1)
    print("Static only: spacing, width, tail, S sum+pending MiB, carry sum+PNG MiB, extra 3D tile MiB")
    for spacing,depth,w in [(2.4,64,4096),(9.6,16,3072)]:
        q=sizes(Plan((depth,w,w),spacing))
        print(spacing,w,q["tail"],(q["candidate_floats"]+q["candidate_pending"])/2**20,
              (q["floats"]+q["png"])/2**20,q["tile"]/2**20)
    print("Small runs: shape, tail, reads, plane chunks, stored, Blosc B, PNG B, active calls")
    for job,blank in [
        (Plan((65,512,257),2.4,batch=2),False),
        (Plan((67,511,269),2.4,True,batch=2),False),
        (Plan((66,529,73),2.4,False,stride=177,batch=2),False),
        (Plan((19,512,256),9.6,True,batch=5),False),
        (Plan((16,575,267),9.6,False,batch=7),False),
        (Plan((21,513,97),9.6,True,stride=61,batch=4),False),
        (Plan((17,19,17),9.6,True,batch=2),True),
    ]:
        ref=replay(job,run_rows,blank)
        alt=replay(job,carry_rows,blank)
        np.testing.assert_array_equal(ref[0],alt[0])
        np.testing.assert_array_equal(ref[1],alt[1])
        assert ref[2:]==alt[2:]
        print(job.shape,tail(job),*alt[-1])
    print("PASS")


if __name__=="__main__":
    main()
