"""Run python -B roi/test_launch.py from the checkout. Only NumPy is needed."""
import json
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import paired_regions as cli
import roi_write

SHAPE = (17, 257, 257)
BOXES = [[3, 1, 5, 2], [0, 0, 1, 1], [3, 1, 5, 2]]
CLAIM = {"inventory_sha256": "af" * 32, "origin_xy": [3, 0]}
CODE = ("hecate_rows.py", "stream_core.py", "roi/grid.py", "roi/tiles.py",
        "roi/roi_core.py", "roi/roi_write.py", "roi/paired_regions.py")
PINS = ("hecate.py", "hecate_shared_output.py", "hecate_9.6um.pth")


def digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def identity_kernel(plan, model, helper, args):
    def evaluate(origins, patches):
        deep = patches.astype(np.float32) / np.float32(255)
        return deep[:, 0], deep
    return np.ones((plan.side, plan.side), np.float32), evaluate


def record_pixels(folder, plan, pair, args, write_png):
    # Exercise the real staged index and launch writer without image codecs.
    folder.mkdir()
    (folder / "pixels").write_bytes(pair[0].tobytes())
    return 0, 0


class Launch(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.src, self.out = self.root / "input", self.root / "export"
        self.src.mkdir()
        self.boxes, self.note, self.saved = (self.root / n for n in ("boxes", "note", "plan"))
        self.boxes.write_bytes(json.dumps(BOXES).encode())
        self.note.write_bytes(json.dumps(CLAIM).encode())
        self.source = ("--source-note", self.note)
        self.check = ("--expect-plan", self.saved)
        self.parser = cli.arguments()
        self.runtime = Mock(spec=["open_volume", "load_model", "write_png"])
        self.runtime.open_volume.return_value = np.full(SHAPE, 7, np.uint8)
        self.enterContext(patch.object(cli.rows, "provider", return_value=self.runtime))
        self.pin = self.enterContext(patch.object(cli.rows, "check_pin"))
        self.enterContext(patch.object(cli.rows, "kernel", identity_kernel))
        self.enterContext(patch.object(roi_write, "_save_pair", record_pixels))

    def parse(self, mode, *options):
        common = ("--spacing-um", 9.57, "--boxes", self.boxes, "--array", "level",
                  "--batch-size", 2, "--cache-mib", 1, "--array-mib", 32)
        return self.parser.parse_args(list(map(str, (mode, *common, *options))))

    def plan(self, *options):
        report = cli.schedule(self.parse("plan", "--shape", *SHAPE, *options))
        self.saved.write_bytes(json.dumps(report).encode())
        return report

    def start(self, *options):
        return cli.run(self.parse("run", "--input", self.src, "--out", self.out,
                                  "--provider", self.root, "--checkpoint", self.root / PINS[2],
                                  *options))

    def reject(self, message, *options):
        with self.assertRaisesRegex(ValueError, message):
            self.start(*options)
        self.pin.assert_not_called()
        self.runtime.load_model.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_resolved_launch_matches_saved_digest_and_checkout(self):
        report = self.plan(*self.source)
        self.start(*self.check, *self.source, "--stride", 32)
        self.pin.assert_called_once_with(self.root / PINS[2], cli.rows.PIN[PINS[2]])
        self.runtime.load_model.assert_called_once_with(self.root / PINS[2], "cpu")
        index = json.loads((self.out / "index.json").read_bytes())
        self.assertEqual([r["box_xyxy"] for r in index["regions"]], BOXES)
        launch = json.loads((self.out / "launch.json").read_bytes())
        root = Path(__file__).resolve().parents[1]
        self.assertEqual(launch, {
            "format": "hecate-rows-launch-v1", "shape_zyx": list(SHAPE), "spacing_um": 9.57,
            "reverse_z": False, "stride": 32, "batch_size": 2, "requested_array": "level",
            "device": "cpu", "precision": "fp32", "cache_mib": 1, "array_mib": 32,
            "boxes_sha256": digest(BOXES), "supplied_source_claim": CLAIM,
            "code_sha256": {n: sha256((root / n).read_bytes()).hexdigest() for n in CODE},
            "pins_sha256": {n: cli.rows.PIN[n] for n in PINS}})
        self.assertEqual(digest(launch), report["launch_sha256"])

    def test_settings_drift_stops_before_checkpoint(self):
        self.plan()
        for change in (("--reverse",), ("--stride", 31), ("--spacing-um", 9.6),
                       ("--batch-size", 1), ("--cache-mib", 2), ("--array-mib", 33),
                       ("--array", "other"), ("--device", "cuda"), self.source):
            with self.subTest(change=change):
                self.reject("settings differ", *self.check, *change)
        with patch.dict(cli.rows.PIN, {"hecate.py": "0" * 64}):
            self.reject("settings differ", *self.check)
        self.plan("--device", "cuda")
        self.reject("settings differ", *self.check, "--device", "cuda", "--precision", "bf16")

    def test_order_repeats_and_parent_extent_matter(self):
        self.plan()
        for boxes in (BOXES[1:] + BOXES[:1], BOXES[:2]):
            with self.subTest(boxes=boxes):
                self.boxes.write_bytes(json.dumps(boxes).encode())
                self.reject("settings differ", *self.check)
        self.boxes.write_bytes(json.dumps(BOXES).encode())
        self.runtime.open_volume.return_value = np.zeros((17, 257, 258), np.uint8)
        self.reject("settings differ", *self.check)

    def test_source_note_requires_matching_plan(self):
        self.plan(*self.source)
        self.reject("requires --expect-plan", *self.source)
        self.reject("settings differ", *self.check)
        for change in ({"origin_xy": None}, {"inventory_sha256": "b" * 64}):
            self.note.write_bytes(json.dumps(CLAIM | change).encode())
            self.reject("settings differ", *self.check, *self.source)

    def test_invalid_claims_fail_in_both_modes(self):
        self.plan(*self.source)
        cases = [[], {"origin_xy": None}, dict(CLAIM, extra=1)]
        cases.extend(dict(CLAIM, inventory_sha256=s) for s in (None, "A" * 64, "0" * 63))
        cases.extend(dict(CLAIM, origin_xy=xy) for xy in ([1], [-1, 0], [True, 0], [0, 1.0]))
        for claim in cases:
            with self.subTest(claim=claim):
                self.note.write_bytes(json.dumps(claim).encode())
                with self.assertRaises(ValueError):
                    self.plan(*self.source)
                self.reject("source note|inventory digest", *self.check, *self.source)

    def test_reused_claim_does_not_identify_input_bytes(self):
        self.plan(*self.source)
        launches = []
        for value in (7, 41):
            self.out = self.root / str(value)
            self.runtime.open_volume.return_value = np.full(SHAPE, value, np.uint8)
            self.start(*self.check, *self.source)
            self.assertEqual((self.out / "region-0001" / "pixels").read_bytes(), bytes([value] * 2))
            launches.append((self.out / "launch.json").read_bytes())
        self.assertEqual(launches[0], launches[1])

    def test_schedule_counters_are_outside_the_launch_digest(self):
        report = self.plan()
        report["touched_groups"] = -1
        self.saved.write_bytes(json.dumps(report).encode())
        self.assertGreater(self.start(*self.check)["touched_groups"], 0)
        launch = json.loads((self.out / "launch.json").read_bytes())
        self.assertIsNone(launch["supplied_source_claim"])

    def test_chunk_layout_still_needs_preflight(self):
        self.plan()
        self.runtime.open_volume.return_value = SimpleNamespace(
            shape=SHAPE, dtype=np.uint8, chunks=SHAPE)
        self.reject("must hold one selected tile", *self.check)

    def test_missing_or_invalid_digest_and_unguarded_run(self):
        for payload in (b"[]", b"{}", b'{"launch_sha256":"wrong"}'):
            self.saved.write_bytes(payload)
            self.reject("settings differ", *self.check)
        self.start()
        self.assertTrue((self.out / "index.json").is_file())
        self.assertFalse((self.out / "launch.json").exists())

    def test_failed_launch_write_leaves_no_export(self):
        self.plan()
        write = Path.write_text

        def fail_launch(path, *args, **kwargs):
            if path.name == "launch.json":
                self.assertNotEqual(path.parent, self.out)
                self.assertFalse(self.out.exists())
                raise OSError("simulated launch write failure")
            return write(path, *args, **kwargs)

        with (patch.object(Path, "write_text", fail_launch),
              self.assertRaisesRegex(OSError, "simulated")):
            self.start(*self.check)
        self.assertFalse(self.out.exists())
        self.assertFalse(list(self.root.glob(".pending-*")))


if __name__ == "__main__":
    unittest.main()
