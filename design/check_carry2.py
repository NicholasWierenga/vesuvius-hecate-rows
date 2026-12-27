"""In-memory CPU equivalence checks. CPython 3.12 and NumPy. No provider."""
from itertools import product
from pathlib import Path
import json
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import stream_core as core
import carry2
import carry

# Z, Y, X, pitch, reverse, stride, nominal batch, pattern
CASES = [
    (109,512,467,2.401,False,128,2,"skip"),
    (109,511,257,2.399,True,128,3,"all"),
    (64,512,9,2.4,False,256,2,"skip"),
    (65,513,7,2.4,False,256,2,"all"),
    (66,529,73,2.4,True,177,2,"all"),
    (65,1025,3,2.4,True,255,3,"all"),
    (67,257,1,2.4,False,1,2,"margin"),
    (109,3,2,2.401,True,128,2,"all"),
    (67,281,283,2.4,True,27,3,"blank"),
    (19,575,67,9.6,True,32,5,"skip"),
    (19,769,257,9.604,True,61,7,"islands"),
    (17,319,1,9.6,False,64,2,"all"),
    (16,512,259,9.6,True,64,3,"skip"),
    (17,1,1,9.6,True,64,1,"blank"),
    (16,65,65,9.6,False,1,3,"all"),
    (17,1,3,9.6,True,1,1,"all"),
]
RUNNERS = {"C":carry.carry_rows, "C2":carry2.carry_rows, "S":core.run_rows,
           "D":lambda *a: core.run_rows(*a,dense=True)}


def check(ok, msg):
    if not ok:
        raise AssertionError(msg)


def starts(n, p, step):
    last = max(0, n-p)
    return [*range(0, last, step), last]


def dimensions():
    checked = 0
    for d, pitch in [(16,9.6),(64,2.4)]:
        p = 4*d
        for h, step in product((1,63,64,65,255,256,257,319,384,385,511,512,513,575,
                                767,768,769,999,1025,1291),range(1,p+1)):
            job = core.Plan((d,h,1),pitch,stride=step)
            overs = [min(h,y+p)-256*(y//256+1) for y in starts(h,p,step)]
            check(max([0]+overs)==carry2.tail(job)==carry.tail(job)<p,"spill bound")
            checked += 1
    for r in range(256):
        a = np.arange(3*(256+r)*5,dtype="u4").reshape(3,256+r,5)
        if r:
            a[0,256,:3] = (0x80000000,0x7FC12345,1)  # signed zero, NaN payload, subnormal
        want = a.copy()
        want[:,:r] = a[:,256:]
        carry2.move_tail(a.view("f4"),r)
        check(np.array_equal(a,want),"raw float words")
    return checked


class Volume:
    def __init__(self,data):
        self.data = data
        self.shape, self.dtype = data.shape, data.dtype
        self.chunks = (7,91,125)
        self.reads = []

    def __getitem__(self, key):
        self.reads.append(tuple(s.indices(n) for s,n in zip(key,self.shape)))
        return self.data[key]


def inputs(case):
    d,h,w,pitch,rev,step,batch,pattern = case
    job = core.Plan((d,h,w),pitch,rev,step,batch)
    p = 256 if pitch < 6 else 64
    data = np.random.default_rng(161).integers(1,151,size=job.shape,dtype="u1")
    if pattern=="skip":
        data[:,:p,:p] = 0
    elif pattern=="islands":
        data[:,190:577] = 0
        data[:,511,256] = 245
    elif pattern=="margin":
        data.fill(0)
        data[(d-64)//2,1,0] = 93
    elif pattern=="blank":
        data.fill(0)
    data.flags.writeable = False
    y,x = np.ogrid[:p,:p]
    window = (((3*y+7*x)%13+1)/16).astype("f4")
    window[0,:3] = 1
    return job,data,window


def weighted(origins, raw, win):
    # Deliberately nonzero even on local zeros within active windows.
    # Blank windows still contribute to the denominator.
    deep = raw.astype("f4")
    deep *= np.float32(1/256)
    flat = deep[:,0].copy()
    for k,(y,x) in enumerate(origins):
        q = np.float32(((y*31+x*13)%79)/128)
        flat[k] += q
        deep[k] += q
    deep[:,raw.shape[1]//2] = 0
    flat[:,0,:3] = (np.nextafter(np.float32(.5),np.float32(0)),.5,
                     np.nextafter(np.float32(.5),np.float32(1)))
    flat *= win
    deep *= win
    return flat,deep


def oracle(case,data,win):
    # Direct sums. No Plan starts/groups, Reader, Band, tail or public quantizer.
    d,h,w,pitch,rev,step,batch,_ = case
    depth,cut = (64,1) if pitch<6 else (16,0)
    p = depth*4
    first = (d-depth)//2
    levels = np.arange(first,first+depth)
    if rev:
        levels = d-1-levels
    selected = data[levels]
    full = np.zeros((depth-2*cut+2,h,w),"f4")
    grid = list(product(starts(h,p,step),starts(w,p,step)))
    calls = []
    for k in range(0,len(grid),batch):
        group = grid[k:k+batch]
        dense = np.zeros((len(group),depth,p,p),"u1")
        active = []
        for y,x in group:
            piece = selected[:,y:y+p,x:x+p]
            if piece.any():
                dense[len(active),:,:piece.shape[1],:piece.shape[2]] = piece
                active.append((y,x))
        if active:
            calls.append(tuple(active))
            flat,deep = weighted(active,dense[:len(active)],win)
        for pos in group:
            y,x = pos
            dest = full[:,y:y+p,x:x+p]
            ny,nx = dest.shape[1:]
            dest[0] += win[:ny,:nx]
            if pos in active:
                i = active.index(pos)
                dest[1] += flat[i,:ny,:nx]
                dest[2:] += deep[i,cut:depth-cut,:ny,:nx]
    check((full[0]>0).all(),"coverage")
    result = np.empty(full[1:].shape,"u1")
    for i,channel in enumerate(full[1:]):
        ratio = channel/full[0]
        result[i] = np.rint(np.maximum(0,np.minimum(ratio,1))*np.float32(255))
    z = int(levels.min())
    return (result[0],result[1:][::-1] if rev else result[1:],z+cut,
            calls,selected,[(z,z+depth,1),(0,w,1)],len(grid))


def exercise(case):
    job,data,win = inputs(case)
    image,volume,z0,calls,selected,(zs,xs),total = oracle(case,data,win)
    h,w = image.shape
    blocks = list(product(range(0,h,256),range(0,w,256)))
    check(job.span==(z0,z0+len(volume)),"depth range")
    if (h,w)==(1,3):
        check(image.tolist()==[[127,128,128]],"nearest-even tie")
    for name,runner in RUNNERS.items():
        src = Volume(data)
        seen, emitted, kept, stats = [], [], [], {}
        def evaluate(origins,raw):
            check(origins==calls[len(seen)],"active batch")
            seen.append(origins)
            check(raw.shape==(len(origins),len(selected),*win.shape) and raw.dtype==np.uint8,"input layout")
            for (y,x),patch in zip(origins,raw,strict=True):
                target = selected[:,y:y+len(win),x:x+len(win)]
                _,ny,nx = target.shape
                check(np.array_equal(patch[:,:ny,:nx],target) and not patch[:,ny:].any()
                      and not patch[:,:,nx:].any(),"input or padding")
            return weighted(origins,raw,win)
        def put(z,y,x,slab):
            check(z==z0 and len(kept)==y and (y,x)==blocks[len(emitted)],"write order")
            target = volume[:,y:y+256,x:x+256]
            check(slab.dtype==np.uint8 and np.array_equal(slab,target),f"{name} 3D")
            emitted.append((y,x))  # borrowed slab must be consumed here
        for y,row in enumerate(runner(job,src,win,evaluate,put,stats)):
            check(len(emitted)==(y//256+1)*((w+255)//256),"early PNG row")
            check(row.dtype==np.uint8 and np.array_equal(row,image[y]),f"{name} 2D")
            kept.append(row)
        check(np.array_equal(np.stack(kept),image),"retained rows")
        check(emitted==blocks and seen==calls,"delivery coverage")
        check(src.reads==[(zs,(y,min(y+91,h),1),xs) for y in range(0,h,91)],"source reads")
        if name in ("C","C2"):
            check(stats=={k:carry.sizes(job)[k] for k in ("floats","png","tile")},"carry sizes")
        else:
            check((stats["total"],stats["active"],stats["calls"],stats["evaluated_chunks"])==
                  (total,sum(map(len,calls)),len(calls),len(blocks)*len(volume)),"stream counters")
    return (len(calls),len(blocks)*len(volume),image.size,volume.size)


def rounding():
    # One multiply by a rounded reciprocal would move the second tie above 0.5.
    job = core.Plan((16,1,2),9.6)
    win = np.ones((64,64),"f4")
    win[0,1] = np.float32(3/16)
    a = np.zeros_like(win)
    a[0,:2] = np.array([126.5,0.5],"f4")/np.float32(255)
    a *= win
    recip = np.rint(a[0,1]*(np.float32(1)/win[0,1])*np.float32(255))
    check(recip==1,"reciprocal sentinel")
    def evaluate(origins,raw):
        return a[None],np.broadcast_to(a,raw.shape)
    for run in RUNNERS.values():
        seen = []
        def sink(z,y,x,block):
            check(block.shape==(16,1,2) and (block==[126,0]).all(),"3D even-down ties")
            seen.append((z,y,x))
        image = list(run(job,np.ones(job.shape,"u1"),win,evaluate,sink,{}))
        check(seen==[(0,0,0)] and np.array_equal(image,[[126,0]]),"2D even-down ties")


def failures():
    class Stop(Exception):
        pass
    def refused(kind,fn):
        try:
            fn()
        except kind:
            return
        raise AssertionError("missing rejection")
    base = np.zeros((2,257,5),"f4")
    for bad,n in [(base,256),(base,-1),(base,2),(base[:,:,::-1],1),(base.view("u4"),1)]:
        refused(ValueError,lambda: carry2.move_tail(bad,n))
    base.flags.writeable = False
    refused(ValueError,lambda: carry2.move_tail(base,1))
    refused(ValueError,lambda: carry2._bind(b"unrecognized source"))
    job,data,win = inputs((17,513,3,9.6,True,61,2,"all"))
    for runner in RUNNERS.values():
        for mode in ("write","wide","evaluate","nonfinite","short"):
            rows, events = [], []
            class Source(Volume):
                def __getitem__(self,key):
                    a = super().__getitem__(key)
                    return a[:,:-1] if mode=="short" else a
            def evaluate(origins,raw):
                if mode=="evaluate":
                    raise Stop()
                a,b = weighted(origins,raw,win)
                if mode=="nonfinite":
                    b[0,2,0,0] = np.nan
                return a,b
            def emit(z,y,x,slab):
                events.append((y,x))
                if mode in ("write","wide") and y==256:
                    raise Stop()
            def consume():
                test = inputs((17,513,257,9.6,True,61,2,"all")) if mode=="wide" else (job,data,win)
                plan,values,weights = test
                rows.extend(runner(plan,Source(values),weights,evaluate,emit,{}))
            refused({"short":ValueError,"nonfinite":FloatingPointError}.get(mode,Stop),consume)
            if mode in ("write","wide"):
                before = [(0,0),(0,256)] if mode=="wide" else [(0,0)]
                check(events==before+[(256,0)] and len(rows)==256,"failure boundary")
            else:
                check(not events and not rows,"unexpected partial output")


if __name__=="__main__":
    if len(sys.argv)!=1:
        raise SystemExit("No arguments. This test uses generated inputs only.")
    schedules = dimensions()
    rounding()
    failures()
    records = [exercise(c) for c in CASES]
    totals = dict(zip(("batches","plane_tiles","image_bytes","evaluated_volume_bytes"),
                      map(sum,zip(*records)),strict=True))
    print(json.dumps(dict(schedules=schedules, cases=len(CASES), runners=list(RUNNERS),
                          verified_against_direct_dense=totals, failure_cases=27, even_down=True)))
