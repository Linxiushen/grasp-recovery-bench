"""Dataset-boundary and action-alignment regression tests for the BC trainer."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from sim_recovery.train import discover_episodes, read_episode


class TrainingDataTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.row = {"seed": 77, "condition": "missed_grasp",
                    "split": "train", "policy": "recovery_teacher"}
        # Frames 1 and 2 are injected. The requested/applied values happen to
        # match at frame 2, so a numeric-difference mask would incorrectly keep it.
        requested = np.broadcast_to(np.arange(4)[:, None] / 4, (4, 4)).astype(np.float32)
        applied = requested.copy()
        applied[1, 3] = -1
        self.arrays = {
            "rgb": np.zeros((4, 12, 12, 3), dtype=np.uint8),
            "proprio": np.repeat(np.arange(4, dtype=np.float32)[:, None], 4, axis=1),
            "action": requested, "applied_action": applied,
            "fault_override": np.array([False, True, True, False]),
            "seed": 77, "condition": "missed_grasp", "policy": "recovery_teacher",
        }
        self.archive = self.root / "missed_grasp_000077.npz"
        self.write_manifest([self.row])
        np.savez(self.archive, **self.arrays)

    def write_manifest(self, rows):
        (self.root / "manifest.json").write_text(json.dumps(rows))

    def test_only_controllable_frames_and_time_aligned_applied_labels(self):
        ep, = discover_episodes(self.root)
        features, labels, skipped = read_episode(ep)
        self.assertEqual(skipped, 2)
        np.testing.assert_array_equal(labels, self.arrays["applied_action"][[0, 3]])
        np.testing.assert_array_equal(features[:, :4], self.arrays["proprio"][[0, 3]])
        # Feature history still advances during an intervention.
        np.testing.assert_array_equal(features[1, 4:8], np.ones(4))

    def test_duplicate_rows_extra_nested_trace_and_missing_file(self):
        self.write_manifest([self.row, self.row])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            discover_episodes(self.root)
        self.write_manifest([self.row])
        traces = self.root / "traces"
        traces.mkdir()
        self.archive.rename(traces / self.archive.name)
        with self.assertRaisesRegex(ValueError, "manifest/file mismatch"):
            discover_episodes(self.root)
        self.archive.touch()
        with self.assertRaisesRegex(ValueError, "manifest/file mismatch"):
            discover_episodes(self.root)
        self.archive.unlink()
        (traces / self.archive.name).unlink()
        with self.assertRaisesRegex(ValueError, "manifest/file mismatch"):
            discover_episodes(self.root)

    def test_held_out_condition_split_and_actor_are_rejected(self):
        for changes in ({"condition": "missed_grasp_fixed"}, {"split": "test"},
                        {"policy": "bc_clean"}):
            with self.subTest(changes=changes):
                self.write_manifest([{**self.row, **changes}])
                with self.assertRaises(ValueError):
                    discover_episodes(self.root)

    def test_archive_identity_and_controllable_action_audit(self):
        ep, = discover_episodes(self.root)
        np.savez(self.archive, **{**self.arrays, "seed": 78})
        with self.assertRaisesRegex(ValueError, "identity"):
            read_episode(ep)
        self.arrays["applied_action"][0, 0] = .5
        np.savez(self.archive, **self.arrays)
        with self.assertRaisesRegex(ValueError, "controllable frames"):
            read_episode(ep)

    def test_old_command_only_data_cannot_be_silently_reused(self):
        ep, = discover_episodes(self.root)
        self.arrays.pop("applied_action")
        np.savez(self.archive, **self.arrays)
        with self.assertRaisesRegex(ValueError, "recollect"):
            read_episode(ep)
