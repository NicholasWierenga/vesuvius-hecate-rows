"""Original generated-test reducer. Requires the published stream_core primitives on sys.path.

There is no model or I/O here. Sink slabs are valid only within the callback.
The cost is persistent numerical buffer capacity. Reader/model/codec costs are separate.
"""
from bisect import bisect_left
from dataclasses import dataclass
import numpy as np
from stream_core import Reader, quantized

T = 256


@dataclass(frozen=True)
class Cut:
    y: int
    length: int         # current vertical window
    before: int         # incoming float rows
    after: int          # outgoing float rows
    prefix: int         # incoming, already final depth rows
    saved: int          # outgoing quantized depth rows
    emit: int           # physical tile height emitted during this sweep, or 0

    @property
    def rows(self):
        return self.length - self.after

    @property
    def wide(self):
        return max(self.before, self.after)


def cuts(job):
    """Compute one row transition at a time. Both terminal displacements may be short."""
    _, h, _ = job.shape
    p = min(job.side, h)
    prev_end = 0
    starts = iter(job.starts(h))
    y = next(starts)
    while y < h:
        stop = next(starts, h)
        b = y % T
        n = stop - y
        emit = min(T, b+n) if b+n >= T or stop == h else 0
        yield Cut(y, p, prev_end-y, y+p-stop, b, b+n-emit, emit)
        prev_end, y = y+p, stop


def geometry(job):
    """Pure sizes. Never allocate a full field to calculate a full-field bound."""
    _, h, w = job.shape
    e = job.span[1] - job.span[0]
    f = 4 * (e+2)
    cap = fringe_rows = max_saved = max_overlap = max_flat = cut_lower = 0
    for a in cuts(job):
        # A stripe's previous PNG bytes were consumed before this sweep started.
        front = max(e*a.prefix, e*a.saved+a.rows)
        cap = max(cap, f*a.wide + front)
        fringe_rows = max(fringe_rows, a.length-a.wide)
        max_saved = max(max_saved, a.prefix, a.saved)
        max_overlap = max(max_overlap, a.before, a.after)
        max_flat = max(max_flat, a.rows)
        cut_lower = max(cut_lower, f*a.after + e*a.saved)
    cap = (cap + 3) & ~3
    fringe = f * fringe_rows * min(w, job.side)
    tile = e * min(T, h) * min(T, w)
    return dict(capacity_per_x=cap, fringe_rows=fringe_rows, pool=cap*w,
                fringe=fringe, tile=tile, total=cap*w+fringe+tile,
                peak_saved_depth_rows=max_saved, peak_float_overlap=max_overlap,
                max_png_rows=max_flat, cut_lower_per_x=cut_lower)


def sections(job):
    """An atomic section is never cut by an origin, a patch end or either wrap."""
    w, p = job.shape[2], job.side
    starts = tuple(job.starts(w))
    stops = tuple(min(w, x+p) for x in starts)
    edges = sorted({w, *starts, *stops, *range(0,w,T), *range(0,w,p)})
    return edges, tuple((x, bisect_left(edges,x), bisect_left(edges,nx),
                        bisect_left(edges,end)) for x,nx,end in
                       zip(starts, starts[1:]+(w,), stops, strict=True))


class Frontier:
    def __init__(self, job, sink):
        self.job = job
        _, self.h, self.w = job.shape
        self.z, stop = job.span
        self.e = stop - self.z
        self.c = self.e + 2
        self.shape = geometry(job)
        self.cap = self.shape['capacity_per_x']
        self.pool = np.empty(self.cap*self.w, dtype=np.uint8)
        self.fringe = np.empty((self.c, self.shape['fringe_rows'], min(job.side,self.w)),
                               dtype=np.float32)
        self.tile = np.empty((self.e,min(T,self.h),min(T,self.w)), dtype=np.uint8)
        self.edges, self.xplan = sections(job)
        self.sink = sink
        self.writes = 0
        self.rowplan = iter(cuts(job))
        self.ready = 0
        self._begin()

    def _begin(self):
        self.cut = next(self.rowplan, None)
        self.xidx = self.prev_end = 0

    def _raw(self,l,r):
        return self.pool[l*self.cap:r*self.cap]

    def _deep(self, raw, count, width):
        # Stored row-major, depth inside row. Extend without moving an old prefix.
        return raw[:count*self.e*width].reshape(count,self.e,width).swapaxes(0,1)

    def _flat(self, raw, width):
        a = self.cut
        start = self.e*a.saved*width
        return raw[start:start+a.rows*width].reshape(a.rows,width)

    def _emit(self, top, left, height, width):
        slab = self.tile[:, :height, :width]
        self.sink(self.z, top, left, slab[::-1] if self.job.reverse else slab)
        self.writes += self.e

    def _settle(self, l, r, raw, upper, lower):
        # No later origin can reach this section above a.y+a.rows.
        a = self.cut
        b, n, k = a.prefix, a.rows, a.wide
        w = r-l
        dx = l % T
        page = self._deep(raw, a.saved, w)
        flat = self._flat(raw, w)
        if a.emit and b:
            self.tile[:, :b, dx:dx+w] = self._deep(raw,b,w)
        # Once copied, the old prefix is dead. For non-flushing cuts, preserve it.
        first = a.emit-b if a.emit else 0
        for start, arr in ((0, upper), (k, lower)):
            end = min(n, start+arr.shape[1])
            if end <= start:
                continue
            src = arr[:, :end-start]
            if not (src[0] > 0).all():
                raise FloatingPointError("uncovered point")
            quantized(src[1],src[0],flat[start:end])
            if start < first:
                size = min(end,first)-start
                dst = self.tile[:,b+start:b+start+size,dx:dx+w]
                quantized(src[2:,:size],src[0,:size],dst)
            if end > first:
                j = max(start, first)
                off = j-first if a.emit else b+j
                dst = page[:,off:off+end-j]
                quantized(src[2:,j-start:],src[0,j-start:],dst)
        if a.emit and (r%T == 0 or r == self.w):
            left = l-dx
            self._emit(a.y-b,left,a.emit,r-left)
        # Logical float row 0 is anchored at the far end. Copy forward only
        # in disjoint runs, even if the last hop is a single row.
        for j in range(n, k, n):
            count = min(n,k-j)
            upper[:,j-n:j-n+count] = upper[:,j:j+count]
        hi = max(0,k-n)
        if a.after>hi:
            j = max(0,n-k)
            upper[:,hi:a.after] = lower[:,j:j+a.after-hi]

    def put(self, y, x, window, flat, deep):
        a = self.cut
        if not a or y != a.y or self.xidx >= len(self.xplan):
            raise ValueError("row order")
        origin, left, final, stop = self.xplan[self.xidx]
        if x != origin:
            raise ValueError("column order")
        p, m = self.job.side, self.job.margin
        k = a.wide
        for i in range(left,stop):
            l,r = self.edges[i:i+2]
            w = r-l
            raw = self._raw(l,r)
            # First logical float rows are at the end of the section.
            # Increasing K adds rows before this address, never relocates them.
            upper = raw[(self.cap-4*self.c*k)*w:].view(np.float32).reshape(
                k,self.c,w)[::-1].swapaxes(0,1)
            u = l%p
            lower = self.fringe[:,:a.length-k,u:u+w]
            if i >= self.prev_end:
                upper[:,a.before:].fill(0)
                lower.fill(0)
            col = slice(l-x,r-x)
            for start,part in ((0,upper),(k,lower)):
                if part.shape[1] == 0:
                    continue
                patch = slice(start,start+part.shape[1])
                part[0] += window[patch,col]
                if flat is not None:
                    part[1] += flat[patch,col]
                    part[2:] += deep[m:m+self.e,patch,col]
            if i < final:
                self._settle(l,r,raw,upper,lower)
        self.prev_end = stop
        self.xidx += 1

    def rows(self):
        a = self.cut
        if a is None or self.xidx != len(self.xplan):
            raise ValueError("unfinished sweep")
        if a.y+a.rows == self.h and a.saved:
            # The last Y interval can finish two different tile rows.
            for l,r in zip(self.edges,self.edges[1:]):
                dx = l%T
                self.tile[:,:a.saved,dx:dx+r-l] = self._deep(self._raw(l,r),a.saved,r-l)
                if r == self.w or r%T == 0:
                    self._emit(self.h-a.saved,l-dx,a.saved,dx+r-l)
        # One newly owned row is safe for a caller to keep after this yield.
        for i in range(a.rows):
            out = np.empty(self.w,dtype=np.uint8)
            for l,r in zip(self.edges,self.edges[1:]):
                out[l:r] = self._flat(self._raw(l,r),r-l)[i]
            self.ready += 1
            yield out
        self._begin()


def run(job, volume, window, evaluate, write3, stats=None, *, poison=False):
    """Generated-test API with the same nominal evaluation order and synchronous sink."""
    p = job.side
    if tuple(volume.shape)!=tuple(job.shape) or np.dtype(volume.dtype)!=np.uint8:
        raise ValueError("volume")
    if window.shape!=(p,p) or window.dtype!=np.float32 or not (np.isfinite(window) & (window>0)).all():
        raise ValueError("weights")
    band=Frontier(job,write3)
    if poison:
        band.pool.fill(255)  # all-ones float32 is a NaN, forcing accidental stale reads to fail
        band.tile.fill(255)
        band.fringe.fill(np.nan)
    reader=Reader(job,volume)
    buf=np.empty((job.batch,job.depth,p,p),np.uint8)
    total=active=calls=0
    for group in job.groups():
        live=[]
        for origin in group:
            sample=buf[len(live)]
            if min(job.shape[1:])<p:
                sample.fill(0)
            if reader.copy(*origin,sample):
                live.append(origin)
        if live:
            flat,deep=evaluate(tuple(live),buf[:len(live)])
            if (flat.shape!=(len(live),p,p) or deep.shape!=(len(live),job.depth,p,p)
                    or flat.dtype!=np.float32 or deep.dtype!=np.float32):
                raise ValueError("evaluator contract")
            calls+=1
        idx=0
        for origin in group:
            if origin[0]!=band.cut.y:
                yield from band.rows()
            if idx<len(live) and live[idx]==origin:
                band.put(*origin,window,flat[idx],deep[idx])
                idx+=1
            else:
                band.put(*origin,window,None,None)
        assert idx==len(live)
        if live:
            del flat,deep
        active+=idx
        total+=len(group)
    yield from band.rows()
    if band.ready!=job.shape[1] or band.cut is not None:
        raise ValueError("incomplete output")
    allocated=dict(pool=band.pool.nbytes,fringe=band.fringe.nbytes,tile=band.tile.nbytes)
    if any(band.shape[k]!=v for k,v in allocated.items()) or sum(allocated.values())!=band.shape["total"]:
        raise AssertionError("arena sizes")
    if stats is not None:
        stats.update(total=total,active=active,calls=calls,stripes_read=reader.reads,
                     evaluated_chunks=band.writes,frontier_arrays=allocated)
