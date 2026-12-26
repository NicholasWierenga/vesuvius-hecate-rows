"""Additional generated-only stripe cases. Run python -B testreview/extra.py."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stream_core import Plan, run_rows
from design.carry import carry_rows, tail


def check(height, spill):
    # One blank stripe, then a signal only on the first reverse input plane.
    source = np.zeros((19, height, 2), dtype="u1")
    source[17, 256:, 1] = 1
    source.flags.writeable = False
    job = Plan(source.shape, 9.6, reverse=True, stride=64, batch=3)
    assert job.span == (2, 18) and tail(job) == spill
    taps = np.ones((64,64), dtype="f4")
    level = (np.arange(1,17, dtype="f4") / np.float32(32))[None,:,None,None]
    gold = np.zeros_like(source)
    for z in range(2,18):
        gold[z,256:,1] = round((18-z)*255/32)
    picture = np.zeros(source.shape[1:], dtype="u1")
    picture[256:,1] = 128

    def evaluate(origins, raw):
        assert raw[:,0].any((1,2)).all() and not raw[:,1:].any()
        ok = raw[:,0].astype("f4")
        return ok * np.float32(.5), ok[:,None] * level

    for name, runner, options in (
        ("stream", run_rows, {}), ("dense", run_rows, {"dense":True}),
        ("carry", carry_rows, {}),
    ):
        actual = np.zeros_like(source)
        writes, stats = [], {}
        def save(z,y,x,block):
            assert (z,x) == (2,0) and block.dtype == np.uint8
            assert block.shape == (16, min(256,height-y), 2)
            writes.append(y)
            actual[2:18,y:y+256] = block

        rows = list(runner(job,source,taps,evaluate,save,stats,**options))
        assert writes == list(range(0,height,256))
        np.testing.assert_array_equal(np.stack(rows), picture, strict=True)
        np.testing.assert_array_equal(actual, gold, strict=True)
        if name != "carry":
            assert stats["accumulator_bytes"] == 4*18*2*(height if name=="dense" else 64)
            assert stats["pending_bytes"] == 17*256*2
        print(name, height, spill, "passed")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without optimization")
    for case in ((512,0), (513,1), (575,63)):
        check(*case)
