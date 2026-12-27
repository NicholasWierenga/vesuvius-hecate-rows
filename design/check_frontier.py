"""Generated CPU comparisons. Check each output's order without coupling their clocks."""
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

if not __debug__:
    raise SystemExit("Run with assertions enabled")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stream_core import Plan, run_rows
from design import frontier as F
from design.frontier_cpu import capacity, limited
from design import check_carry2 as ref

check = ref.check


def costs(job):
    """Compare retained blend/output arrays only. The alternative banks are arithmetic."""
    _, h, w = job.shape
    e = job.span[1]-job.span[0]
    f = 4*(e+2)
    length, width = min(job.side,h), min(job.side,w)
    g = F.geometry(job)
    k = front = 0
    for a in F.cuts(job):
        k = max(k,a.wide)
        front = max(front,e*a.prefix,e*a.saved+a.rows)
    fixed = (f*k+((front+3)&~3))*w + f*(length-k)*width + g["tile"]
    # Use slack in the existing pool to shrink the required horizontal fringe.
    floor = min(length,(g["capacity_per_x"]-front)//f)
    raised = g["pool"] + f*(length-floor)*width + g["tile"]
    c = ref.carry2.sizes(job)
    return dict(S=f*length*w+(e+1)*min(h,256)*w, C2=c["floats"]+c["tile"]+c["png"],
                F=g["total"], fixed=fixed, raised=raised)


def exercise(case):
    job,data,win = ref.inputs(case)
    mask = case[-1]
    if type(mask) is int:
        # The batch across the first two origin rows is [(0,129), (128,0)].
        data = np.zeros_like(data)
        data[:,0,384] = mask & 1
        data[:,256,0] = mask & 2
        data[:,512,384] = 5
        data.flags.writeable = False
    image,deep,z0,batches,selected,(zs,xs),total = ref.oracle(case,data,win)
    if type(mask) is int:
        active = set(origin for group in batches for origin in group)
        check(((0,129) in active, (128,0) in active)==(bool(mask&1),bool(mask&2)),"cross-row mask")
    h,w = image.shape
    addresses = list(product(range(0,h,256),range(0,w,256)))
    timing = {}
    for name,run in (("S",run_rows),("C2",ref.carry2.carry_rows),("F",limited(capacity(job))),
                     ("F-poison",lambda *a: F.run(*a,poison=True))):
        src = ref.Volume(data)
        seen, events, rows, stats = [], [], [], {}

        def evaluate(origins, raw):
            check(origins==batches[len(seen)] and raw.shape==(len(origins),len(selected),*win.shape)
                  and raw.dtype==np.uint8,"evaluator inputs")
            seen.append(origins)
            for (y,x),patch in zip(origins,raw,strict=True):
                target = selected[:,y:y+len(win),x:x+len(win)]
                _,ny,nx = target.shape
                check(np.array_equal(patch[:,:ny,:nx],target) and not patch[:,ny:].any()
                      and not patch[:,:,nx:].any(),"raw or padding")
            return ref.weighted(origins,raw,win)

        def consume(z,y,x,slab):
            check((y,x)==addresses[len(events)] and z==z0,"depth origin order")
            check(slab.dtype==np.uint8 and np.array_equal(slab,deep[:,y:y+256,x:x+256]),"depth values")
            events.append(len(rows))  # never keep the borrowed slab

        for y,row in enumerate(run(job,src,win,evaluate,consume,stats)):
            check(row.dtype==np.uint8 and np.array_equal(row,image[y]),"map row")
            rows.append(row)
        check(np.array_equal(np.stack(rows),image),"retained rows")
        check(len(events)==len(addresses) and seen==batches,"coverage")
        check(src.reads==[(zs,(y,min(y+91,h),1),xs) for y in range(0,h,91)],"source sequence")
        if name.startswith("F"):
            check(sum(stats["frontier_arrays"].values())==capacity(job),"capacity")
            check((stats["total"],stats["calls"],stats["active"],stats["evaluated_chunks"])==
                  (total,len(batches),sum(map(len,batches)),len(addresses)*len(deep)),"counts")
        timing[name] = events
    check(timing["F"]==timing["F-poison"],"initial contents changed timing")
    return image.size,deep.size,len(addresses),len(batches),int(timing["F"]!=timing["S"])


def consumer():
    """A standalone masked evaluator with a direct five-point oracle in physical Z."""
    job = Plan((17,257,65),9.6,reverse=True,stride=64,batch=3)
    data = np.zeros(job.shape,"u1")
    data[0] = 255  # excluded from the reversed central crop
    expected = np.zeros_like(data)
    image = np.zeros(job.shape[1:],"u1")
    for y,x,q in [(0,0,0),(65,64,8),(192,0,0),(200,32,4),(256,64,12)]:
        data[1:,y,x] = np.arange(1,17)
        expected[1:,y,x] = data[1:,y,x]+q
        image[y,x] = 80+q
    y,x = np.ogrid[:64,:64]
    win = ((1+(y>=32))*(1+2*(x>=32))).astype("f4")
    calls = [((0,0),),((64,1),),((192,0),(192,1),(193,0)),((193,1),)]
    clocks = {}
    for name,runner in (("S",run_rows),("C2",ref.carry2.carry_rows),("F",limited(capacity(job)))):
        src = ref.Volume(data)
        src.chunks = (5,95,32)
        rows,clock,seen = [],[],[]
        output = np.zeros_like(data)
        def evaluate(origins,raw):
            check(origins==calls[len(seen)],"literal batch")
            seen.append(origins)
            check(raw.dtype==np.uint8 and len(origins)==len(raw),"literal input type")
            for (y,x),patch in zip(origins,raw,strict=True):
                check(np.array_equal(patch,data[16:0:-1,y:y+64,x:x+64]),"literal patch")
            q = np.array([8*x+4*(y%64) for y,x in origins],"f4")[:,None,None]
            factor = raw.any(axis=1)*win/np.float32(256)
            return (raw[:,0]+q+64)*factor,(raw+q[:,None])*factor[:,None]
        def save(z,y,x,slab):
            check((z,y,x)==(1,len(clock)*256,0) and slab.shape==(16,min(256,257-y),65),"literal key")
            check(slab.dtype==np.uint8,"literal output type")
            output[z:z+16,y:y+256,:] = slab
            clock.append(len(rows))
        rows.extend(runner(job,src,win,evaluate,save,{}))
        check(all(row.shape==(65,) and row.dtype==np.uint8 for row in rows),"literal row type")
        check(len(clock)==2 and seen==calls and np.array_equal(output,expected)
              and np.array_equal(image,np.stack(rows)),"consumer values")
        check(src.reads==[((1,17,1),(y,min(y+95,257),1),(0,65,1)) for y in (0,95,190)],"reads")
        clocks[name] = clock
    return clocks


def failures():
    def refuse(kind,fn):
        try:
            fn()
        except kind:
            return
        raise AssertionError("expected rejection")
    job,data,window = ref.inputs((19,257,257,9.6,False,64,1,"all"))
    limit = capacity(job)
    src = ref.Volume(data)
    def forbidden(*args):
        raise AssertionError("unexpected callback")
    for value in (None,False,0,-1,1.1):
        refuse(ValueError,lambda:limited(value))
    refuse(MemoryError,lambda:list(limited(limit-1)(job,src,window,forbidden,forbidden,{})))
    run = limited(limit)
    refuse(ValueError,lambda:list(run(job,src,window,forbidden,forbidden,{"total":1})))
    refuse(ValueError,lambda:capacity(Plan((16,10**12,1),9.6,stride=1)))
    refuse(ValueError,lambda:capacity(Plan((16,1,1),np.array(9.6))))
    pending = run(job,src,window,forbidden,forbidden)
    src.chunks = (1,0,1)
    refuse(ValueError,lambda:next(pending))
    check(not src.reads,"premature source read")
    class Stop(Exception):
        pass
    for mode in ("sink","eval","shape","nonfinite","abandon"):
        events,rows,stats = [],[],{}
        fault = Stop()
        def evaluate(origins,raw):
            if mode=="eval" and origins==((128,0),):
                raise fault
            a,b = ref.weighted(origins,raw,window)
            if mode=="shape":
                return a,b[:,:-1]
            if mode=="nonfinite":
                a[0,0,0] = np.nan
            return a,b
        def save(z,y,x,slab):
            if mode=="sink" and (y,x)==(256,256):
                raise fault
            events.append((y,x))
        it = run(job,data,window,evaluate,save,stats)
        if mode=="abandon":
            for _ in range(257):
                next(it)
            it.close()
        elif mode in ("shape","nonfinite"):
            refuse(ValueError if mode=="shape" else FloatingPointError,lambda:list(it))
        else:
            try:
                rows.extend(it)
            except Stop as err:
                check(err is fault,"wrong callback failure")
            else:
                raise AssertionError("swallowed error")
            check((len(rows),len(events))==((193,3) if mode=="sink" else (64,0)),"failure timing")
        check(stats=={},"incomplete run reported success")


def lifetime_example():
    """Deliberate contract violation. An evaluator reuses still-live predictions."""
    job = Plan((16,65,1),9.6,stride=32,batch=2)
    data = np.ones(job.shape,"u1")
    win = np.ones((64,64),"f4")
    result = {}
    for name,run in (("S",run_rows),("F",limited(capacity(job)))):
        flat = np.full((2,64,64),.25,"f4")
        def evaluate(origins,raw):
            return flat,np.zeros(raw.shape,"f4")
        it = run(job,data,win,evaluate,lambda *args:None,{})
        next(it)
        flat[1].fill(.75)  # invalid: caller must not change a live prediction
        result[name] = int(next(it)[0])
        it.close()
    check(result=={"S":64,"F":128},"lifetime example")
    return result


if __name__=="__main__":
    if len(sys.argv)!=1:
        raise SystemExit("Generated examples only. No paths or flags.")
    cases = ref.CASES + [(67,513,385,2.4,False,128,2,m) for m in (0,1,2,3,"blank")] + [
        (67,513,353,2.4,True,96,2,"all"),(67,602,495,2.4,False,128,2,"skip"),
        (19,257,257,9.6,False,64,3,"all"),(19,602,769,9.6,True,32,5,"islands")]
    failures()
    invalid = lifetime_example()
    schedule = consumer()
    results = [exercise(c) for c in cases]
    examples = {str((h,w,pitch)):costs(Plan((67,h,w),pitch))
                for h,w,pitch in [(512,769,2.4),(513,385,2.4),(602,495,2.4),(602,769,9.6)]}
    totals = dict(zip(("map_values","depth_values","slab_calls","evaluator_calls"),
                      map(sum,zip(*(r[:4] for r in results))),strict=True))
    print(json.dumps(dict(cases=len(cases),per_runner=totals,
                          different_interleavings_F_vs_S=sum(r[4] for r in results),
                          rows_before_each_slab=schedule,unsupported_mutation=invalid,
                          principal_bytes=examples),indent=2))
