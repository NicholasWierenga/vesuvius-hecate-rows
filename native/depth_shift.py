"""Two consistent generated bundles can disagree on the depth of one score."""
from io import BytesIO
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

if __name__ == "__main__" and len(sys.argv) != 1:
    raise SystemExit("This generated lesson accepts no paths or options.")

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "native"), str(ROOT / "bench")]
from numcodecs import blosc
import check_result
import compare
from test_generated import fixture


class Corners(tuple):
    """In-memory input for source_mask. Invented omissions, never a real inventory."""
    empty = bytes(109 * 128 * 128)

    def __truediv__(self, key):
        return Corners((*self, int(key)))

    def open(self, mode, *, buffering):
        _, row, col = self
        i = row * 166 + col
        if 1 <= i <= 998:
            raise FileNotFoundError
        if i not in (0, 19089):
            return BytesIO(self.empty)
        raw = bytearray(self.empty)
        z, y, x = (23, 0, 0) if i == 0 else (84, 14681, 21230)
        raw[(z * 128 + y % 128) * 128 + x % 128] = 1
        return BytesIO(raw)


def require_exact_copy(left, right):
    same = compare.compare(left, right)
    if not same["ok"] or same["nonempty_arrays"] != [2, 2] or same["file_digest_mismatches"]:
        raise RuntimeError("Generated controls disagree")


def main():
    blosc.set_nthreads(1)
    print("Generated only. The real source omits the corner chunk used here.", flush=True)
    with TemporaryDirectory(prefix="generated-depth-") as tmp, patch("job_guard.headroom"):
        a, b = (Path(tmp) / name for name in ("original", "copy"))
        fixture(a, "S")
        shutil.copytree(a, b)
        left, right = a / "bundle", b / "bundle"
        before = check_result.check(ROOT, a, "S", Corners())
        require_exact_copy(left, right)
        print("Original and unchanged copy match.", flush=True)

        volume = right / "volume.zarr"
        (volume / "84.57.82").rename(volume / "83.57.82")
        after = check_result.check(ROOT, b, "S", Corners())
        if after != before:
            raise RuntimeError("The control changed a counter")
        print("Both individual checks pass with identical counters.", before, flush=True)
        report = compare.compare(left, right)
        depth = report["volume"]
        if (report["ok"] or report["png"]["changed"] or not all(report["metadata_equal"].values())
                or depth["changed"] != 2 or depth["max_abs"] != 1
                or depth["one_absent_chunks"] != 2 or report["file_digest_mismatches"] != 2):
            raise RuntimeError("Unexpected comparison result")
        print("The map is unchanged. Two volume values differ.")
        for z, expected in ((83, [0, 1]), (84, [1, 0])):
            values = []
            for root in (left, right):
                tile, _, _ = compare.read_tile(root / "volume.zarr" / f"{z}.57.82")
                values.append(int(tile[14681 % 256, 21230 % 256]))
            if values != expected:
                raise RuntimeError("Unexpected value at the changed point")
            print(f"X 21230, Y 14681, Z {z} changed from {values[0]} to {values[1]}.")


if __name__ == "__main__":
    main()
