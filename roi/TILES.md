# Reading a sparse set of Hecate input windows

`TileReader` accepts a Hecate Rows `Plan` and an already-open, immutable local
uint8 ZYX array. It uses Python 3.12 and NumPy. The caller owns the source and
its lifetime. Use a separate reader for each serial consumer.
Run this import from the checkout root in normal Python mode. Supply your
own `plan`, `volume`, `origins` and synchronous `consume` callback.

```python
import numpy as np
from roi.tiles import TileReader

reader = TileReader(plan, volume, cache_bytes=32 * 2**20)
raw = np.empty((plan.depth, plan.side, plan.side), dtype=np.uint8)
for y, x in origins:
    active = reader.copy(y, x, raw)
    consume(y, x, raw, active)  # Finish using this buffer before the next copy.
counts = reader.stats()
```

Origins are integer coordinates inside the full source. Repeats and arbitrary
order are valid. Use a separate writable, non-overlapping NumPy destination.
Every successful call overwrites it, including zero padding below and to the
right. The returned Python boolean is true if **any** selected voxel in the
window is nonzero. This includes the two input planes omitted from fine-depth
output. A nonzero voxel elsewhere in a cached tile has no effect.

The reader takes the depth interval from `plan.begin` through
`plan.begin + plan.depth` (exclusive). For a reverse plan it reverses those
planes. This matches reversing the entire source before a floor-centred crop,
including when the spare depth is odd. The caller controls evaluation order,
batch membership, blending and any zero contributions from blank windows.

## Layout and memory

- Ordinary NumPy arrays and read-only NPY memmaps use a virtual
  `side × side` XY grid. Regular Zarr arrays use their declared XY chunks.
  Sources must support basic positive-step indexing and return uint8 ndarrays.
- A miss issues one basic slice for the selected Z interval and the intersecting
  grid cell, clipped at the source edges. It never scans intervening rows or
  columns. A source chunk as wide as the volume will still cost that full width.
- The minimum byte budget is
  `depth * min(height, tile_height) * min(width, tile_width)`. For the NumPy
  grid it is at most 64 KiB at depth 16 or 4 MiB at depth 64. Construction
  rejects an insufficient budget before reading pixels.
- Tiles are detached from backend scratch and source views. Least recently
  used entries are evicted **before** a miss is read. A tile can be read again
  after eviction. The budget covers retained uint8 payload only. Also allow
  for the caller's arrays, one returned source block, per-tile Python objects,
  backend and codec buffers, and OS caching. A backend can decode several
  full 3D chunks per slice. The budget cannot bound process memory or disk I/O.

An invalid origin or destination fails before any source access. A read error,
unexpected tile shape or wrong tile dtype aborts the copy, clears the destination
and cache, and invalidates the reader. Propagate the error and discard the job.
The cleared destination is never a valid blank result. An array interface
cannot distinguish a legitimate fill chunk from a missing chunk silently
returned as fill, or detect wrong values with the expected shape and dtype.

## Reading the counters

`stats()` returns a fresh JSON-safe snapshot. Counts are cumulative per reader.

| Key | Meaning |
| --- | --- |
| `copies`, `active` | Completed windows and the subset containing at least one nonzero voxel. |
| `copied_bytes`, `padding_bytes` | In-bounds bytes and zero padding written to completed windows. Repeated windows count again. |
| `tile_shape`, `source_chunks` | Largest selected tile in ZYX and the declared native chunk shape, or null for an unchunked source. |
| `tile_reads`, `read_bytes` | Successful tile loads and their selected uint8 payload. Includes reloads and unused parts of those tiles. |
| `chunk_touches` | Logical native 3D chunk intersections for successful reads, including repeats and fill chunks. Null for unchunked arrays. |
| `cache_hits`, `cache_evictions` | Tile lookups served from cache and entries removed to make room. Failure cleanup is excluded. |
| `cache_tiles`, `cache_bytes` | Current entry count and retained uint8 bytes. |
| `cache_peak_bytes`, `cache_limit_bytes` | Peak retained payload and configured capacity. |
| `failed` | A window failed during assembly. Prior successful tile loads still count, even within that window. |

For chunk depth `cz`, each XY miss intersects
`(stop - 1) // cz - begin // cz + 1` native depth chunks. This is a logical
count. Physical requests and encoded bytes depend on storage and caching.

## Verification

From the checkout root run
`python -B -m unittest discover -s roi -p "test_tiles.py" -v`. The tests use
generated data, including a short-lived NPY file here. The optional uncompressed
Zarr v2 case uses an in-memory store and was tested with Zarr 3.5.0.

The equality checks compare each byte and the activity flag with two controls.
One slices NumPy directly after applying the whole-volume orientation.
The other starts a fresh stock `Reader` for each anchor and zeroes its
destination as the stock row runner does for padding. A fresh reader permits
backward jumps despite the stock reader discarding earlier rows. These checks
exercise input preparation only. They make no claim about model predictions.
