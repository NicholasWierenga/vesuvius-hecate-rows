"""Original generated ZYX test field. Requires Python 3.12 and NumPy."""
import hashlib
from pathlib import Path
import numpy as np

out = Path("fold.npy")
z, y, x = np.ogrid[:19, :73, :53]
# A tilted zigzag layer under a narrow sloping line, with integer dither.
surface = 7 + abs((x + 2*y) % 18 - 9) // 3
background = 18 + ((5*z + 17*y + 31*x + x*y) % 14)
layer = np.maximum(0, 91 - 25*abs(z - surface))
line = ((abs(3*x - y - 42) <= 12) & (abs(z - surface - 1) <= 1))
a = (background + layer + 82*line).astype(np.uint8)
a[:, 31:36, 6:13] = 0
a[0, 31:36, 6:13] = 250  # nonzero only on a plane outside the central slab
a[:, 60:63, 45:50] = 0
with out.open('xb') as f:
    np.save(f, a, allow_pickle=False)
print(out.name, a.shape, a.dtype, hashlib.sha256(out.read_bytes()).hexdigest())
