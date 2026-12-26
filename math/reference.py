"""Small CPU gather oracle for generated Hecate-style arithmetic samples.

Independent reference only. Inputs are synthetic bytes and synthetic probabilities.
The caller supplies a float32 2D blend window. This module never imports model code.
"""

from itertools import product
import numpy as np

F = np.float32


def placements(length, side, hop):
    span = max(0, length - side)
    return tuple(min(k * hop, span) for k in range(1 + (span + hop - 1) // hop))


def gather(volume, window, predictor, *, depth, margin, divisor, reverse=False,
           hop=None, batch_size=1, volumetric=True):
    """Return uint8 output and active nominal-batch groups on small generated inputs.

    predictor(origins, normalized, occupied) receives a tuple of active (y,x)
    coordinates in one nominal batch, normalized BZYX float32 arrays, and BYX
    column occupancy. It returns post-sigmoid float32 BZYX or BYX probabilities.
    All-empty nominal groups remain empty and do not call the predictor.
    This intentionally uses extra memory. It is not the bounded implementation.
    """
    D, H, W = volume.shape
    P = window.shape[0]
    stride = P // 2 if hop is None else hop
    if (volume.dtype != np.uint8 or window.dtype != np.float32
            or window.shape != (P, P) or not (0 < stride <= P and batch_size > 0)
            or not (D >= depth > 2 * margin >= 0 and depth % 2 == 0 and min(H, W) > 0)
            or not np.isfinite(window).all() or not (window > 0).all()):
        raise ValueError("invalid synthetic fixture")
    # Express the center selection on a list of original indices, after orientation.
    oriented = tuple(range(D))[:: -1 if reverse else 1]
    lower = (D - depth) // 2
    z = oriented[lower:lower+depth]
    sy, sx = placements(H, P, stride), placements(W, P, stride)
    roster = tuple(product(sy, sx))
    batches, forecasts = [], {}
    raw = volume[list(z)]
    support = np.max(raw, axis=0) != 0
    canvas = np.pad(raw, ((0,0),(0,max(0,P-H)),(0,max(0,P-W))))
    for n in range((len(roster)+batch_size-1)//batch_size):
        nominal = roster[n*batch_size:(n+1)*batch_size]
        active = tuple((r,c) for r,c in nominal if np.any(support[r:r+P,c:c+P]))
        batches.append(active)
        if active:
            sample = np.array([canvas[:,r:r+P,c:c+P] for r,c in active], dtype=F)
            occupied = sample.max(axis=1) != 0
            prediction = predictor(active, sample / F(divisor), occupied)
            required = (len(active),) + ((depth,) if volumetric else ()) + (P,P)
            if prediction.shape != required or prediction.dtype != np.float32:
                raise ValueError("post-sigmoid mock shape or dtype")
            forecasts.update(zip(active, prediction))

    # Gather one coordinate at a time by incident origins. Do not use a
    # prediction-sized numerator, denominator, sliding stripe or chunk partition.
    dst = np.zeros(volume.shape if volumetric else (H,W), dtype='u1')
    locations = tuple(range(margin, depth-margin)) if volumetric else (None,)
    for y,x in np.ndindex(H,W):
        covering = [(r,c) for r in sy if r <= y < r+P for c in sx if c <= x < c+P]
        mass = F(0)
        for r,c in covering:
            mass += window[y-r,x-c]
        for t in locations:
            moment = F(0)
            for r,c in covering:
                if (r,c) not in forecasts:
                    continue
                q = (y-r,x-c) if t is None else (t,y-r,x-c)
                prob = forecasts[r,c][q]
                term = F(prob * F(support[y,x])) * window[y-r,x-c]
                moment = F(moment + term)
            scaled = F(moment/mass)
            if not np.isfinite(scaled):
                raise FloatingPointError("nonfinite synthetic prediction")
            val = round(float(F(min(F(1),max(F(0),scaled))*F(255))))
            dst[(y,x) if t is None else (z[t],y,x)] = val
    return dst, tuple(batches)


def selftest():
    # A single top row sees exactly the floored weight on every true Hann patch.
    # Constant weights elsewhere are placeholders, never used as Hann coefficients.
    window = np.full((64,64), F(.001), dtype=F)
    fixture = np.ones((16,1,97),dtype='u1')
    bits = np.array([0x3bc0c0bd,0x3bc0c0c0,0x3bc0c0c3],dtype='u4').view('f4')
    def run(vals):
        def synthetic(origins, normalized, occupied):
            assert origins == ((0,0),(0,32),(0,33))
            assert np.all(occupied[:,0]) and not occupied[:,1:].any()
            return np.broadcast_to(vals[:,None,None], occupied.shape)
        result, _ = gather(fixture,window,synthetic,depth=16,margin=0,divisor=255,
                           batch_size=3,volumetric=False)
        return int(result[0,33])
    assert (run(bits),run(bits[::-1])) == (2,1)
    p, weight = F(1/510), F(.001)
    numerator = F(p*weight)
    assert round(float(F(numerator/weight)*F(255))) == 0
    assert round(float(numerator)/float(weight)*255) == 1
    assert placements(64,64,32)==(0,)
    assert placements(65,64,32)==(0,1)
    assert placements(97,64,32)==(0,32,33)
    assert placements(257,64,32)==(0,32,64,96,128,160,192,193)
    # Fine patch, activation from a margin plane only. Odd-depth reverse selects
    # original Z=[2,66) descending. Index 65 is ignored by forward selection.
    x = np.zeros((67,1,2),dtype='u1')
    x[65,0,0] = 255
    def probe(origins, normalized, occupied):
        assert normalized[0,0,0,0] == F(255)/F(200)
        assert occupied.sum()==1
        return np.broadcast_to(np.arange(1,65,dtype=F)[None,:,None,None]/F(128),
                               normalized.shape)
    fine = np.full((256,256),F(.001),dtype=F)
    out, groups = gather(x,fine,probe,depth=64,margin=1,divisor=200,reverse=True)
    assert groups==(((0,0),),)
    assert np.flatnonzero(out[:,0,0]).tolist()==list(range(3,65))
    assert (out[64,0,0],out[3,0,0]) == (4,126)
    assert not out[:,0,1].any()
    out, groups = gather(x,fine,probe,depth=64,margin=1,divisor=200)
    assert groups==((),) and not out.any()
    # Empty leading patches cannot shift nominal batch boundaries.
    x = np.zeros((16,1,257),dtype='u1')
    x[0,0,96]=1
    def constant(origins, normalized, occupied):
        return np.full(occupied.shape,F(.5),dtype=F)
    out,groups = gather(x,window,constant,depth=16,margin=0,divisor=255,
                        batch_size=3,volumetric=False)
    assert groups==(((0,64),),((0,96),),())
    assert np.count_nonzero(out)==1 and out[0,96]==128
    print("Synthetic gather checks passed")


if __name__=="__main__":
    selftest()
