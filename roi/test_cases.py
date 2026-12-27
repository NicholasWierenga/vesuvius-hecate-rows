"""Exercise both request presets without any source images or model."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().with_name("cases.py")


class ReplayTests(unittest.TestCase):
    def test_boxes_without_site_packages(self):
        with tempfile.TemporaryDirectory() as parent:
            folder = Path(parent) / "new requests"
            command = [sys.executable, "-I", "-S", "-B", str(SCRIPT), str(folder)]
            subprocess.run(command, check=True, capture_output=True)
            self.assertEqual({p.name for p in folder.iterdir()},
                             {"boxes-whole.json", "boxes-strip.json"})
            for name, u, v, w, h, side in [
                ("whole", 2560, 1792, 5308, 3671, 64),
                ("strip", 7936, 512, 15827, 1024, 256),
            ]:
                boxes = json.loads((folder / f"boxes-{name}.json").read_text(encoding="utf-8"))
                self.assertEqual(len(boxes), 7)
                self.assertEqual([((l + r) // 2, (t + b) // 2) for l, t, r, b in boxes[:3]],
                                 [(u, v), (u + 72, v + 16), (u + 144, v + 32)])
                self.assertEqual(boxes[3], [0, 0, 117, 75])
                self.assertEqual(boxes[4], [w - 141, h - 91, w, h])
                self.assertEqual(boxes[5][:2], [w // 4 + 7, 3*h // 4 - 95])
                self.assertEqual(boxes[6], [w - side - 24, v - 50, w - side + 40, v + 47])
                self.assertEqual(sum((r-l)*(b-t) for l, t, r, b in boxes), 100523)
            before = {p.name: p.read_bytes() for p in folder.iterdir()}
            self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)
            self.assertEqual({p.name: p.read_bytes() for p in folder.iterdir()}, before)

    def test_guarded_plans(self):
        with tempfile.TemporaryDirectory() as parent:
            folder = Path(parent) / "new plans"
            subprocess.run([sys.executable, "-I", "-B", str(SCRIPT), str(folder), "--plan"],
                           check=True, stdout=subprocess.PIPE)
            for name, groups, slots, result_bytes in [
                ("whole", 40, 314, 100523 * 22),
                ("strip", 22, 43, 100523 * 110),
            ]:
                report = json.loads((folder / f"plan-{name}.json").read_text(encoding="utf-8"))
                self.assertEqual(report["touched_groups"], groups)
                self.assertEqual(report["touched_patches"], slots)
                self.assertEqual(report["planned_arrays"]["result_bytes"], result_bytes)
                self.assertEqual(report["planned_arrays"]["cache_bytes"], 128 * 2**20)
                self.assertRegex(report["launch_sha256"], "^[0-9a-f]{64}$")
