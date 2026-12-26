"""Generated arithmetic gates for the bounded row bridge.

Run python -B math/gates.py --bridge-dir DIR where DIR contains stream_core.py.
Use --oracle-only for the model-independent fixture checks without a bridge.
"""

import argparse
from pathlib import Path
import sys
import numpy as np

from reference import gather, selftest

F = np.float32
PROFILES = {2.4: (64, 256, 1, 200), 9.6: (16, 64, 0, 255)}


def fixtures():
    # Surface one: all sampled weights are the true floor at y=0.
    yield "tie", np.ones((16, 1, 97), dtype="u1"), 9.6, False, 32, 2
    sparse = np.zeros((18, 1, 257), dtype="u1")
    sparse[1, 0, 96] = 1
    yield "batch-blanks", sparse, 9.6, True, 32, 3
    for tag, shape, reverse, stride, batch in (
        ("cross-row", (17, 65, 66), False, 32, 3),
        ("right-tail", (19, 5, 260), True, 29, 3),
        ("bottom-tail", (19, 257, 3), False, 31, 4),
        ("whole-step", (16, 129, 2), True, 64, 2),
    ):
        z, y, x = np.ogrid[tuple(slice(n) for n in shape)]
        volume = ((97*z + 31*y + 53*x + 7) % 256).astype("u1")
        volume[:, (7*y[0] + x[0]) % 11 == 0] = 0
        yield tag, volume, 9.6, reverse, stride, batch
    # The signal is present only in one orientation, and only in a fine margin.
    fine = np.zeros((67, 2, 3), dtype="u1")
    fine[65, 0, 1] = 255
    yield "fine-margin", fine, 2.4, True, 128, 1
    yield "outside-slab", fine, 2.4, False, 128, 1


def signals(name, origins, raw, three):
    """Synthetic post-sigmoid substitutes only. No trained model assumptions."""
    b, d, p, _ = raw.shape
    if name == "tie":
        # Ascending versus descending accumulation changes byte 2 to byte 1.
        values = np.array([0x3bc0c0bd, 0x3bc0c0c0, 0x3bc0c0c3], dtype="u4").view("f4")
        out = np.empty((b, p, p), dtype=F)
        for i, (_, x) in enumerate(origins):
            out[i].fill(values[(0, 32, 33).index(x)])
            if x == 0:
                out[i, 0, 0] = F(1 / 510)
        return np.broadcast_to(out[:, None], raw.shape) if three else out
    if name == "fine-margin":
        if three:
            z = np.arange(1, d + 1, dtype=F) / F(128)
            return np.broadcast_to(z[None, :, None, None], raw.shape)
        return np.full((b, p, p), F(.5), dtype=F)
    # Depth, origin, batch slot, and local coordinates all affect the mock.
    key = np.array([3*r + 5*c + 43*i + 7*b for i, (r,c) in enumerate(origins)])
    y, x = np.ogrid[:p, :p]
    plane = (key[:, None, None] + 13*y + 11*x + raw[:, 0] + raw[:, -1]*2)
    if not three:
        return ((plane % 251) + 1).astype(F) / F(256)
    z = np.arange(d)[None, :, None, None]
    return (((plane[:, None] + 59*z + raw) % 251) + 1).astype(F) / F(256)


def check(case, bridge=None):
    name, volume, pitch, reverse, stride, batch = case
    d, p, m, divisor = PROFILES[pitch]
    D, H, W = volume.shape
    y, x = np.ogrid[:p, :p]
    # Deliberately asymmetric to expose swapped axes and wrong crop offsets.
    window = ((3*y + 17*x) % 97 + 1).astype(F) / F(128)
    if name == "tie":
        window[0].fill(F(.001))

    expected_calls = []
    def probe(origins, normalized, occupied, three):
        raw = np.rint(normalized * F(divisor)).astype("u1")
        np.testing.assert_array_equal(np.any(raw, axis=1), occupied)
        if not three:
            expected_calls.append((origins, raw))
        return signals(name, origins, raw, three)

    def oracle(three):
        return gather(volume, window, lambda *a: probe(*a, three),
                      depth=d, margin=m, divisor=divisor, reverse=reverse,
                      hop=stride, batch_size=batch, volumetric=three)

    expected_2d, roster = oracle(False)
    expected_3d, volumetric_roster = oracle(True)
    assert roster == volumetric_roster
    if name == "tie":
        assert roster == (((0,0),(0,32)), ((0,33),))
        assert expected_2d[0, 33] == 2 and expected_2d[0, 0] == 0
        assert (expected_3d[:, 0, 33] == 2).all() and not expected_3d[:, 0, 0].any()
    elif name == "fine-margin":
        assert np.flatnonzero(expected_3d[:, 0, 1]).tolist() == list(range(3, 65))
        assert expected_3d[3, 0, 1] == 126 and expected_3d[64, 0, 1] == 4
        assert expected_2d[0, 1] == 128 and np.count_nonzero(expected_2d) == 1
    elif name == "batch-blanks":
        assert roster == (((0,64),), ((0,96),), ())
        assert np.count_nonzero(expected_2d) == 1
    elif name == "outside-slab":
        assert roster == ((),) and not expected_2d.any() and not expected_3d.any()
    elif name == "cross-row":
        assert roster == (((0,0),(0,2),(1,0)), ((1,2),))
    if not bridge:
        return

    Plan, run_rows = bridge
    original = volume.copy()
    calls = []
    def evaluate(origins, raw):
        assert isinstance(origins, tuple) and origins
        scheduled, data = expected_calls[len(calls)]
        assert origins == scheduled and raw.dtype == np.uint8
        np.testing.assert_array_equal(raw, data)
        calls.append(origins)
        mask = np.any(raw, axis=1)
        a = signals(name, origins, raw, False) * mask * window
        b = signals(name, origins, raw, True) * mask[:, None] * window
        return a, b

    actual_3d = np.zeros_like(volume)
    written = np.zeros((H,W), dtype=bool)
    wanted_z = (D - d + int(reverse)) // 2 + m
    def write3(z0, y0, x0, data):
        assert z0 == wanted_z and data.dtype == np.uint8
        n, dy, dx = data.shape
        assert n == d - 2*m and 1 <= dy <= 256 and 1 <= dx <= 256
        assert 0 <= y0 <= H-dy and 0 <= x0 <= W-dx
        ys, xs = slice(y0,y0+dy), slice(x0,x0+dx)
        assert not written[ys,xs].any(), "duplicate output region"
        written[ys,xs] = True
        actual_3d[z0:z0+n,ys,xs] = data

    job = Plan(shape=volume.shape, spacing=pitch, reverse=reverse, stride=stride, batch=batch)
    actual_2d = np.stack(list(run_rows(job, volume, window, evaluate, write3)))
    assert actual_2d.dtype == np.uint8
    assert calls == [batch for batch in roster if batch]
    np.testing.assert_array_equal(volume, original)
    np.testing.assert_array_equal(actual_2d, expected_2d)
    np.testing.assert_array_equal(actual_3d, expected_3d)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oracle-only", action="store_true")
    parser.add_argument("--bridge-dir", type=Path, default=Path(__file__).resolve().parent.parent)
    args = parser.parse_args()
    if not __debug__:
        parser.error("run without -O to retain all validation checks")
    bridge = None
    if not args.oracle_only:
        sys.path.insert(0, str(args.bridge_dir.resolve()))
        from stream_core import Plan, run_rows
        bridge = Plan, run_rows
    selftest()
    for case in fixtures():
        check(case, bridge)
        print("bridge" if bridge else "oracle", case[0], "passed")


if __name__ == "__main__":
    main()
