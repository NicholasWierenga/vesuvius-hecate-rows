"""Invented paired scores for offline exploration. No input scan or model is used."""

import json
from pathlib import Path

import numpy as np
from numcodecs import Blosc
from PIL import Image
import zarr


_W, _H, _Z = 1537, 1025, 21
_START, _STOP = 3, 19
_TILE = 256
_CENTER = np.array([2, 5, 17, 56, 143, 239, 187, 93, 41, 22, 29, 74, 132, 84, 29, 6], dtype="u1")


def _glow(distance):
    return np.exp(-np.square(distance))


def _wave(phase):
    return 0.5 + 0.5 * np.cos(phase)


def _tile(x0, y0):
    """Use absolute pixel coordinates so each folded ribbon crosses tiles smoothly."""
    axis = np.arange(_TILE, dtype="f4")
    u = axis[None, :] + (x0 - _W // 2)
    v = axis[:, None] + (y0 - _H // 2)
    for cx, cy, radius, twist in ((-429, 113, 422, 2.55), (464, -108, 395, -2.15),
                                  (229, 275, 168, 1.5)):
        dx, dy = u - cx, v - cy
        r2 = (dx * dx + dy * dy) / (radius * radius)
        angle = twist * np.square(np.maximum(1 - r2, 0))
        c, s = np.cos(angle), np.sin(angle)
        u, v = cx + c * dx - s * dy, cy + s * dx + c * dy

    # Along-stream and cross-stream coordinates, with a little small-scale shear.
    a = u + 19 * np.sin(v / 57) + 9 * np.sin(v / 32 + u / 67)
    b = (v + 0.19 * u + 73 * np.sin(u / 144) - 37 * np.sin(u / 72 - v / 221)
         + 8 * np.sin(u / 31 + v / 53) + 1.8 * np.sin(u / 9 - v / 19))
    mist = (_glow(b / (69 + 15 * np.cos(a / 114)))
            + _glow((b - 202 + 43 * np.sin(a / 179)) / 52) * (0.32 + 0.55 * _wave(a / 124 + 1))
            + _glow((b + 231 - 41 * np.sin(a / 86)) / 67) * (0.45 + 0.48 * _wave(a / 82 - 2))
            + 0.34 * _glow((np.abs(b) - 425 + 31 * np.sin(a / 167)) / 38))
    bands = _wave(b / 9.2 + 1.7 * np.sin(a / 126 + b / 48)) ** 3
    threads = _wave(b / 2.1 + 3 * np.sin(a / 57 - b / 21)) ** 5
    flecks = (_wave(a / 11 + 3.8 * np.sin(b / 15 - a / 37)) ** 8
              * _wave(b / 3.1 + 2.8 * np.sin(a / 27 + b / 4) + 2) ** 5)
    light = 0.16 + 0.28 * _wave(a / 102 + b / 27) + 0.32 * bands + 0.13 * threads
    flat = np.minimum(255, 2 + 251 * mist * (light + 0.88 * flecks))

    # Two independently travelling crests produce a second field with genuine Z variation.
    front = 8.18 + 1.8 * np.sin(a / 149 + b / 78) + 1.3 * np.sin(b / 49 - a / 64)
    back = 15.05 + 1.5 * np.sin(a / 118 - b / 69) + 0.63 * np.sin(a / 47)
    first = mist * (0.09 + 0.86 * light + 0.11 * bands + 0.56 * flecks)
    second = mist * (0.10 + 0.42 * _wave(a / 71 - b / 39) + 0.19 * flecks)
    deep = np.empty((_STOP - _START, _TILE, _TILE), dtype="u1")
    for i, z in enumerate(range(_START, _STOP)):
        value = first * _glow((z - front) / 1.72) + second * _glow((z - back) / 1.56)
        deep[i] = np.rint(255 * np.minimum(value, 1))
    return np.rint(flat).astype("u1"), deep


def _anchors(x0, y0, flat, deep):
    """Distinct byte sentinels for direction, axis order, seams and a native origin."""
    def mark(x, y, value, profile):
        u, v = x - x0, y - y0
        if 0 <= u < _TILE and 0 <= v < _TILE:
            flat[v, u] = value
            deep[:, v, u] = profile

    z = np.arange(_START, _STOP)
    mark(0, 0, 37, 19 - z)
    for k, (x, y) in enumerate(((255, 255), (256, 255), (255, 256), (256, 256)), 1):
        mark(x, y, 110 + k, 16 * (z - _START) + k)
    for k, (dx, dy) in enumerate(((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1))):
        mark(_W // 2 + dx, _H // 2 + dy, 225 + k, _CENTER + k)


def make_demo(path: Path) -> Path:
    """Create a new, exclusively owned demo directory under an existing parent."""
    path = Path(path)
    path.mkdir()
    # The checkpoint basename is required by the paired schema. It names the
    # simulated layout only. Both metadata records explicitly mark this demo.
    meta = {
        "synthetic_demo": True,
        "checkpoint": "hecate_9.6um.pth",
        "shape_yx": [_H, _W],
        "sampling_um": 9.604,
        "central_depth": _STOP - _START,
        "stride": 32,
        "precision": "fp32",
        "probabilities": "uint8 = round(255 * probability); no min-max scaling",
        "reverse_z": True,
    }
    target = zarr.open_array(
        str(path / "volume.zarr"), mode="w-", zarr_format=2, dtype="u1",
        shape=(_Z, _H, _W), chunks=(1, _TILE, _TILE), fill_value=0,
        compressor=Blosc(cname="zstd", clevel=3, shuffle=Blosc.BITSHUFFLE),
    )
    target.attrs.update({
        **meta,
        "axes": ["z", "y", "x"],
        "z_order": "same as input",
        "spacing_um": [meta["sampling_um"]] * 3,
        "evaluated_z_interval": [_START, _STOP],
        "outside_evaluated_z": "zero; not evaluated",
        "background": "empty CT columns zeroed; no intensity threshold",
    })
    # The one-pixel fringe and unevaluated depths intentionally have no chunks.
    image = np.zeros((_H, _W), dtype="u1")
    for y in range(0, _H - 1, _TILE):
        for x in range(0, _W - 1, _TILE):
            flat, deep = _tile(x, y)
            _anchors(x, y, flat, deep)
            image[y:y + _TILE, x:x + _TILE] = flat
            target[_START:_STOP, y:y + _TILE, x:x + _TILE] = deep
    Image.fromarray(image).save(path / "image.png")
    (path / "image.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return path
