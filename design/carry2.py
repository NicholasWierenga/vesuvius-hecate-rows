"""Optional CPU C2 experiment for this checkout. No worker or launcher hooks."""
import ast
from hashlib import sha256
from operator import index
from pathlib import Path

import numpy as np
import stream_core as core

C_PIN = "7ca24696548ce83485da9bf212f12f4fdd917e44c1e16383e6b524ebac5cbf58"
STREAM_PIN = "dc5fb41f4b83d4b801dd6c3d476c16ca60542b8fd050df6b175502452ad04228"
HERE = Path(__file__).resolve().parent
T = 256


def move_tail(sums, extra):
    """Move the spill only. The caller retains C's separate zeroing step."""
    extra = index(extra)
    if (type(sums) is not np.ndarray or sums.ndim != 3 or sums.dtype != np.float32
            or not sums.flags.c_contiguous or not sums.flags.writeable
            or not 0 <= extra < T or min(sums.shape) < 1
            or (extra and sums.shape[1] != T + extra)):
        raise ValueError("expected the contiguous float32 carry accumulator")
    if extra:
        for plane in sums:
            plane[:extra] = plane[T:T+extra]


def _bind(source):
    """Load just the three pinned definitions, in a separate namespace."""
    if sha256(source).hexdigest() != C_PIN:
        raise ValueError("expected the original LF bytes of design/carry.py")
    path = HERE.parent / "stream_core.py"
    if Path(core.__file__).resolve() != path or sha256(path.read_bytes()).hexdigest() != STREAM_PIN:
        raise ValueError("expected the matching stream_core.py")
    code = source.decode("utf-8")
    names = ("tail", "sizes", "carry_rows")
    functions = [ast.get_source_segment(code, node) for node in ast.parse(code).body
                 if isinstance(node, ast.FunctionDef) and node.name in names]
    old = "sums[:,:extra] = sums[:,T:T+extra]"
    if len(functions) != 3 or functions[-1].count(old) != 1:
        raise ValueError("unexpected carry definitions")
    functions[-1] = functions[-1].replace(old, "move_tail(sums, extra)")
    ns = dict(__name__=__name__, T=T, np=np, Reader=core.Reader,
              quantized=core.quantized, move_tail=move_tail)
    exec(compile("\n\n".join(functions), "<pinned C with per-plane move>", "exec"), ns)
    return tuple(ns[name] for name in names)


tail, sizes, carry_rows = _bind((HERE / "carry.py").read_bytes())
