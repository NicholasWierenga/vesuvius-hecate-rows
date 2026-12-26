# Run the real Hecate model on a generated input

We checked this CPU workflow on WSL2 Ubuntu 24.04.3 with CPython 3.12.3 on x86-64. Start in the project root. Use a new environment and a trusted local wheel directory containing the matching PyPI packages and the official PyTorch CPU wheel for 2.9.1. This optional lock is specific to those Linux builds. If you have already activated a compatible Python 3.12 environment, keep the shell options and skip the three lines that create and activate the environment and run pip.

```bash
set -euo pipefail
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --no-index --find-links ./wheelhouse --require-hashes -r linux/requirements-cpu.txt
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B hecate_rows.py --help
python -B math/gates.py
python -B design/check_io.py
python -B design/carry.py
python -B -m unittest discover -s bench -p 'test_*.py'
```

These generated checks expect eight arithmetic passes, eight I/O passes, seven carry cases ending in `PASS` and nine unit tests ending in `OK`. They never open a checkpoint. Stop here for a model-free check.

For a prediction, follow the [offline provider layout](../USAGE.md#install-the-providers-and-weights) and preserve the MIT notice. Use the two trusted files under `ref/main/` and the original `weights/hecate_9.6um.pth`. Keep the same Bash session at the project root. Each trial needs unused names for `fold.npy`, `rows` and `stock`. The first file is created exclusively. Repeat in a fresh directory with the same provider layout.

```bash
export TORCH_FORCE_WEIGHTS_ONLY_LOAD=1
ck=weights/hecate_9.6um.pth
test "$(stat -c %s "$ck")" -eq 522576086
echo "809f4f10f7cb7afa19b4bee0f7d2ab31edd7e11b664f9f210cc9c17f22fcfe5d  $ck" | sha256sum -c -
python -B linux/smoke.py
args=(--input fold.npy --spacing-um 9.6 --reverse --device cpu --precision fp32 --batch-size 1 --checkpoint "$ck")
python -B hecate_rows.py --provider ref/main "${args[@]}" --out rows
```

The generated array has 19 planes, 73 rows and 53 columns. Expect two active patches and two calls. Open `rows/image.png`, `rows/image.json` and `rows/volume.zarr`. With reversed depth the model evaluates original planes 2 through 17. The saved volume keeps the original order. Planes 0, 1 and 18 must be zero.

To compare the two outputs with the release provider's separate runs, use fresh output names.

```bash
mkdir stock
python -B ref/main/hecate.py "${args[@]}" --output stock/image.png --output-3d stock/volume.zarr
python -B bench/compare.py stock rows
```

Look for `"ok": true`, `"nonempty_arrays": [2, 2]` and zero changed pixels and voxels. This checks execution on invented values. It says nothing about ink recognition.

## Result on the test machine

The PNG and the complete Zarr matched the release provider at all 3,869 pixels and 73,511 voxels. Both outputs were nonempty, the metadata matched, and no files differed by digest. This check used CPU FP32, two overlapping patches and a reversed input. It used invented values without reading any scroll. It does not establish parity on other devices, data or precision settings.
