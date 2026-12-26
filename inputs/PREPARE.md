# Two locked Hecate input arrays

See [input provenance](../inputs.md) for the source and noncommercial permissions. The preparation scripts take no volume or output override. They require Python 3.12, NumPy and Requests. They write into their own directory. Change into the private checkout’s `inputs/` directory containing the preparation scripts and no prior acquisition. Return to the project root after validation. Do not distribute cache, arrays, receipts or credentials.

Set numerical thread limits to one and use one invocation at a time. For Windows, compile the included local CRC64/NVME accelerator and run these commands. The single downloaded array release is pinned by four public headers. Acquisition uses up to three concurrent anonymous HTTPS requests and the full raw object cache. Budget 8 GiB free and a 4 GiB transfer limit. Re-running acquisition after success is refused.

```sh
gcc -O3 -shared -o checksum.dll checksum.c
python -B prepare_inputs.py --acquire --compiled checksum.dll
python -B verify_inputs.py
```

On Linux use `gcc -O3 -shared -fPIC -o checksum.so checksum.c` and pass `--compiled checksum.so`. Load only a library compiled locally from the included C source. Omitting `--compiled` uses a slower bitwise-equivalent pure Python checksum. Use `python -B prepare_inputs.py --offline --compiled checksum.dll` to check a completed local acquisition without network. The separate `verify_inputs.py` never performs any network operations and independently pools the selected coarse source planes using uint16 sums and quotient/remainder nearest-even rounding.

The helper first checks all 56 untruncated source rows and four pinned group or array headers. The body requests use the observed ETag with `If-Match`, exact length and CRC64/NVME from each response. Local file hashes are recorded separately. A second row and metadata observation checks the selected keys and validators before publishing either output. An unexplained disappearance aborts the run. The independent verifier compares every object's linkage to both recorded rows, complete output membership, byte-for-byte fine copies and rounded coarse values. These checks describe a particular source observation. They do not promise future availability.

Use `fine.zarr` and `coarse.zarr` as bare local Zarr v2 arrays. They retain full declared input depth and use C-order uint8, slash-separated 128-pixel XY chunks, fill zero and no compression. The array root contains a `.zarray` and `0/Y/X` chunks, without a group wrapper. Spacing is supplied explicitly to the consuming CLI. Use 2.399 µm in forward order for fine and 9.596 µm in reverse for coarse. No reversal takes place during preparation.

In the aggregate audit, the array digest covers the exact generated `.zarray` bytes followed by chunk payloads in ascending numeric Y then X order. It does not include directory names, compressed bytes or timestamps. Inventory and HTTP logs remain private.

## Observed preparation and independent check

The metadata-only screening in `inputs.md` preceded the selection lock. The subsequent authorized acquisition retained the specified PHerc0139 w029 release only. The HTTP body counts below include the two complete inventory observations and data acquisition. They exclude preliminary metadata scouting, HTTP headers and protocol overhead. All 1,720 responses succeeded without retries. The 56 rows and four pinned headers matched on both observations, including every selected ETag. Nothing was rendered or scored.

| Quantity | Observed |
| --- | ---: |
| Source data objects | 1600 |
| Object response bodies | 2,857,369,600 B |
| Array metadata and row listing bodies | 6,640,270 B |
| Initial inventory wall time | 3.2 s |
| Conditional acquisition, preparation and final inventory wall time | 135.52 s |
| Independent local verification wall time | 34.687 s |

These are individual phase times. The initial and final phases were launched separately. They are not an end-to-end latency measurement. The verifier reports a local digest for each normalized input. Keep these receipts with your own copy. Fine chunks matched the source byte-for-byte and all coarse chunks matched the independent integer nearest-even calculation. The post-acquisition code and private files remain separate from Hecate inference.
