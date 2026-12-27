# Frontier · two output streams with a bounded blend buffer

Frontier (F) is an optional NumPy reducer for an evaluator you supply. It returns 2D byte rows and hands a slab covering the evaluated depth interval to a synchronous callback for each 256 × 256 spatial tile. It can use less persistent blend storage than the [row ring S](../stream_core.py) and [carry C2](CARRY2.md). **Check your shape first.** In the generated 513 × 385 example F needs 37,707,840 bytes for its three arrays, while S needs 31,440,640.

[See how peak memory changed across two generated workloads](BANDS.md). There is no model, worker mode, file writer or command for real inputs here. This supplement leaves the published implementations and their measurements unchanged.

## Run the checks

Use a clean, trusted checkout with LF line endings, CPython 3.12 and NumPy. This checkout must contain `design/check_frontier.py`. The reference code comes from Hecate Rows revision `8312af8cade835d6d4e19e87151108d47e663949`. At the checkout root run

```sh
python -I -B design/check_frontier.py
```

The check takes no inputs. Keep assertions enabled. It prints JSON for generated values and a deliberate invalid-lifetime example. Only the test materializes dense references.

## Use the six-argument interface

Save the following block as `frontier_example.py` in the trusted checkout root. Run `python -B frontier_example.py` there. The example needs that directory on the Python import path. Use `-I` only for the checker above. The reversed depth crop uses input planes 2 through 17. The small integers survive multiplication by 255/256 and rounding. The callbacks consume both outputs without collecting the whole delivery.

```python
import numpy as np
from stream_core import Plan
from design.frontier_cpu import capacity, limited

job = Plan((19, 602, 769), 9.6, reverse=True, batch=5)
source = np.broadcast_to(np.arange(19, dtype="u1")[:, None, None], job.shape)
window = np.ones((64, 64), dtype="f4")
rows = limited(5_898_240)
stats = {}

def evaluate(origins, raw):
    deep = raw.astype("f4") * np.float32(1/256)
    deep *= window
    return deep[:, 0].copy(), deep

def write3(z, y, x, slab):
    expected = source[z:z+len(slab), y:y+256, x:x+256]
    if not np.array_equal(slab, expected):
        raise ValueError("physical depth mismatch")

count = 0
for row in rows(job, source, window, evaluate, write3, stats):
    if not np.all(row == 17):
        raise ValueError("map mismatch")
    count += 1
print(count, stats["evaluated_chunks"], capacity(job))
```

Expected output is `602 192 5748512`. The chosen 5,898,240-byte budget fits F's three arrays and excludes S's corresponding buffers for this shape. The Raised layout in the table below ties F at 5,748,512 bytes.

[limited](frontier_cpu.py) accepts a positive Python integer byte count. The first iterator advance checks the arena before reading the source or invoking callbacks. A short budget raises `MemoryError` without switching algorithms. The example adapter accepts plain immutable Python Plan fields and limits the planning sweep and section table to inputs with at most 65,536 patch origins per axis. A chunked source needs a tuple of three positive integer sizes. Use a fresh empty stats dictionary for each run. The [original numerical module](frontier.py) is preserved byte-for-byte and exposes `run` without this budget guard.

**The budget covers only the byte pool, the float workspace for the current patch width and one reusable slab.** Reserve separate memory for the source, reader cache, patch batch, evaluator, weights, working temporaries, section tables, yielded rows and consumer. A large batch or many sections can exhaust available memory even after admission. The usual S payload estimate is specific to S.

## Contracts that matter

- Supply a stable uint8 ZYX source and finite positive float32 weights shaped P × P. The source must keep each returned block valid while the reader uses it. Do not use a reader that overwrites one shared buffer.
- The evaluator gets the active origins in nominal batch order and a borrowed raw uint8 batch in model depth order. Return already weighted float32 arrays shaped B × P × P and B × D × P × P. B here counts active patches. Include both margin planes at fine pitch. Keep float32 additions and division finite. Empty windows add weight to the denominator. The evaluator owns any required support masking. F does not add a mask or check a model.
- Do not retain raw batch views. Returned predictions must stay unchanged until the entire batch has been consumed, **including across iterator pauses**. Fresh arrays per call are simplest. Do not depend on earlier consumer callbacks to change the predictions.
- The sink receives the first evaluated physical Z, top Y, left X and a borrowed uint8 ZYX view clipped to the actual spatial extent. Read it or copy it **before returning**. Raise an exception on write failure. The reducer ignores the sink’s return value. It may have a negative depth stride. Each yielded map row is owned by the caller.
- Compare map rows in Y order and slabs in (Y, X) tile order separately. F can yield rows before delivering their tile. Never assume one shared event order. Exhaust the generator through completion, even after the final row. Treat any earlier side effects as partial if a callback raises or consumption stops. There is no rollback.

## Why the capacity changes

After one Y sweep, the rows above the next origin have received their last contribution. Within that sweep, the same reasoning applies along X. F divides the width at patch starts and ends, tile boundaries and horizontal workspace wraps. It settles a section as soon as the last covering patch has contributed, preserving ordered addition at each position. Already finalized depth bytes and live float rows grow inward from opposite ends of that section's space. A separate patch-width float buffer covers the remaining rows. The last sweep can complete two tile rows.

Let E be the number of evaluated planes, f = 4(E + 2) bytes per float row per column, L = min(P,H), and U = min(P,W). For each cut in `frontier.cuts(job)`, K is the larger incoming or outgoing overlap. B is the larger of E × prefix and E × saved + newly finalized map rows. A is the maximum of fK + B across cuts, rounded up to a multiple of four. F reserves A × W bytes, f × (L − min K) × U bytes and one E × min(256,H) × min(256,W) byte tile.

The following are **named array capacities in bytes**, before input, evaluation and temporary memory. The two right columns are alternative layout calculations in [the check](check_frontier.py), not additional library modes.

| H × W | P / step | S | C2 | F | Fixed | Raised |
|---|---|---:|---:|---:|---:|---:|
| 512 × 769 | 256 / 128 | 62,799,616 | 79,855,872 | 43,851,648 | 43,851,648 | 43,851,648 |
| 513 × 385 | 256 / 128 | 31,440,640 | 42,008,832 | 37,707,840 | 32,366,208 | 31,416,384 |
| 602 × 495 | 256 / 128 | 40,423,680 | 52,850,432 | 36,376,180 | 34,988,672 | 34,475,636 |
| 602 × 769 | 64 / 32 | 6,890,240 | 17,191,424 | 5,748,512 | 6,053,072 | 5,748,512 |

**Fixed** uses max K on every cut, with a separate aligned max B reservation and a correspondingly smaller patch workspace. It can tie or beat F. **Raised** uses available space in A to set a minimum r = min(L, floor((A − max B)/f)). Each cut uses max(K, r). Replacing every K by r can discard live values. This cannot increase the calculated total and sometimes improves it. Other splits can also work. A smaller persistent reservation can still produce a higher peak when temporary allocations overlap. These calculations establish neither a global minimum nor any deployment saving.

## Why the last step needs 166 rows of sums

![After the first 128-row step, Frontier rounds 128 completed rows. The deferred alternative rounds 90 and holds 38 completed rows as sums. Both keep 128 unfinished rows. After the shorter step both round 90 and carry 166 unfinished rows.](depth-rows.svg)

Each bar counts depth rows in one column after its last contribution in that sweep. The example uses a patch side of 256. Rows reserves two buffers of 256 rows each for this shape. Live rows need another patch. Parked rows are complete but await rounding.

In the 602 × 495 fine example, patches start at Y = 0, 128, 256 and 346. The final patch must end at 602, so its start is 602 − 256 = 346. At Y = 256 only 90 rows finish before that start. The other 166 still need contributions.

**Frontier (F)** shares space between finished bytes and live sums. **Deferred (D)** is a separate design with 90 byte rows and 166 float rows. At the first step, 128 rows finish. D parks 128 − 90 = 38 completed rows in the 166 − 128 = 38 spare float slots. At the short step, all 166 slots hold live sums. Of these two designs only D parks completed rows. This deferred layout is specific to the chosen ending. It illustrates the alternative in the [separate generated comparison](BANDS.md).

## Generated results and limits

On CPython 3.12 with NumPy, all 25 cases matched direct full-frame float32 accumulation for S, C2, F and F with poisoned initial buffers. Per arm the check covered 2,869,013 map bytes and 136,372,960 evaluated depth bytes over 106 slab callbacks. The direct [reference](check_carry2.py) shares the generated evaluator, builds its own grid and sums, and checks no model behavior. Some diagnostic patches intentionally score local zeros. A separate masked five-point example checks both physical arrays, input reads and batches by hand.

The streams interleaved differently for F and S in 21 cases. In the masked example the two slab callbacks came after 193 and 193 map rows for F, and after 0 and 256 rows for S and C2. The deliberate contract violation changes the second prediction after the first row on a 16 × 65 × 1 input. It yields 64 for S and 128 for F on row 1. This is why the lifetime rule is required. The checks compare emitted arrays before encoding. They establish no equality of files, inference or accuracy.

This optional numerical example was developed with AI assistance under the [repository license](../LICENSE).
