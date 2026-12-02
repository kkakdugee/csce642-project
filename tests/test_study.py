import copy
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from navigation.pretrain import PretrainingConfig
from navigation.report import build_report
from navigation.study import prepare_study, require_all_training, run_study
from navigation.train_policy import NavigationConfig


class StudyTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.root = self.directory / "main"
        self.recipe_path = self.directory / "pilot.json"
        recipe = {
            "config": asdict(
                NavigationConfig(
                    seed=100,
                    n_envs=2,
                    n_steps=4,
                    batch_size=8,
                    n_epochs=1,
                    lstm_hidden_size=8,
                    max_episode_steps=2,
                    holdout_seed=7,
                    holdout_count=3,
                    progress_reward=0.05,
                )
            ),
            "total_steps": 32,
            "evaluation": {"seed": 0},
            "prior_evaluations": [],
            "runs": [{"seed": 100}],
            "trackers": [
                {
                    "dimensions": dimensions,
                    "config": asdict(
                        PretrainingConfig(
                            grid_shape=(4,) * dimensions,
                            step_size=0.5,
                            n_cells=6,
                            hidden_size=5,
                            batch_size=2,
                            sequence_length=4,
                            train_batches=1,
                            validation_batches=1,
                        )
                    ),
                }
                for dimensions in (2, 3)
            ],
        }
        self.recipe_path.write_text(json.dumps(recipe), encoding="utf-8")
        self.assignments = [
            {
                "repetition": 1,
                "host": "first",
                "policy_seed": 1000,
                "tracker_seeds": {2: 11, 3: 21},
            },
            {
                "repetition": 2,
                "host": "second",
                "policy_seed": 2000,
                "tracker_seeds": {2: 12, 3: 22},
            },
        ]

    def prepare(self, assignments=None):
        return prepare_study(
            self.root,
            self.recipe_path,
            self.assignments if assignments is None else assignments,
            save_steps=[8, 24, 32],
            code_commit="test-fixture",
            workers=2,
        )

    def test_freezes_fresh_matched_assignments_and_rejects_reuse(self):
        path = self.prepare()
        protocol = json.loads(path.read_text())
        self.assertEqual(len(protocol["runs"]), 12)
        self.assertEqual(len(protocol["trackers"]), 4)
        self.assertEqual(protocol["save_steps"], [8, 24, 32])
        self.assertEqual(
            protocol["evaluation"], {"split": "held_out", "count": 3, "seed": 0}
        )
        self.assertEqual(protocol["config"]["progress_reward"], 0.05)
        self.assertEqual(protocol["analysis"]["success_threshold"], 0.9)
        self.assertTrue(all(row["metrics"] is None for row in protocol["trackers"]))
        self.assertEqual(list(self.root.iterdir()), [path])
        before = path.read_bytes()
        with self.assertRaises(FileExistsError):
            self.prepare()
        self.assertEqual(path.read_bytes(), before)

    def test_rejects_repeated_or_pilot_seeds_before_creating_outputs(self):
        for field, value in (
            ("policy_seed", 1001),
            ("policy_seed", 101),
            ("policy_seed", True),
            ("tracker_seeds", {2: 11, 3: 22}),
            ("tracker_seeds", {2: 0, 3: 22}),
            ("tracker_seeds", {2: True, 3: 22}),
        ):
            with self.subTest(field=field, value=value):
                assignments = copy.deepcopy(self.assignments)
                assignments[1][field] = value
                with self.assertRaises(ValueError):
                    self.prepare(assignments)
                self.assertFalse(self.root.exists())

    def test_refuses_a_different_runtime_or_unassigned_host(self):
        path = self.prepare()
        with patch("navigation.study.software_versions", return_value={}):
            with self.assertRaisesRegex(ValueError, "runtime versions"):
                run_study(path, "train")
        with patch("navigation.study.platform.node", return_value="unassigned"):
            with self.assertRaisesRegex(ValueError, "host assigned"):
                run_study(path, "train")
        self.assertEqual(list(self.root.iterdir()), [path])

    def test_two_hosts_train_before_any_held_out_scoring(self):
        path = self.prepare()
        with patch("navigation.study.platform.node", return_value="FIRST"):
            protocol = run_study(path, "train")
            with self.assertRaisesRegex(ValueError, "All planned tracker"):
                run_study(path, "evaluate")
        self.assertEqual(len(list(self.root.glob("**/training.json"))), 6)
        self.assertEqual(list(self.root.glob("**/evaluation-*.json")), [])
        with patch("navigation.study.platform.node", return_value="second"):
            protocol = run_study(path, "train")
        require_all_training(self.root, protocol)
        self.assertEqual(len(list(self.root.glob("**/training.json"))), 12)
        self.assertEqual(list(self.root.glob("**/evaluation-*.json")), [])

        directory = self.root / protocol["runs"][0]["directory"]
        training_path = directory / "training.json"
        original = training_path.read_text()
        invalid = json.loads(original)
        invalid["steps"] -= 8
        training_path.write_text(json.dumps(invalid), encoding="utf-8")
        with patch("navigation.study.platform.node", return_value="second"):
            with self.assertRaisesRegex(ValueError, "training metrics disagree"):
                run_study(path, "evaluate")
        self.assertEqual(list(self.root.glob("**/evaluation-*.json")), [])
        training_path.write_text(original, encoding="utf-8")

        archive = directory / "policy_24_steps.zip"
        archive.rename(directory / "missing.zip")
        with patch("navigation.study.platform.node", return_value="first"):
            with self.assertRaisesRegex(ValueError, "archives are incomplete"):
                run_study(path, "evaluate")
        self.assertEqual(list(self.root.glob("**/evaluation-*.json")), [])
        (directory / "missing.zip").rename(archive)

        modified = archive.stat().st_mtime_ns
        with patch("navigation.study.platform.node", return_value="first"):
            repeated = run_study(path, "train")
            self.assertEqual(repeated["execution"], protocol["execution"])
            run_study(path, "evaluate")
        self.assertEqual(archive.stat().st_mtime_ns, modified)
        with patch("navigation.study.platform.node", return_value="second"):
            run_study(path, "evaluate")
        summary = build_report(self.root, self.directory / "report")
        self.assertEqual(len(summary["runs"]), 12)
        for run in summary["runs"]:
            self.assertEqual(
                [
                    (row["num_timesteps"], row["_n_updates"])
                    for row in run["checkpoints"]
                ],
                [(8, 0), (24, 2), (32, 4)],
            )
            self.assertEqual(run["checkpoints"][-1]["archive"], "policy.zip")
        self.assertEqual(len(summary["saved_threshold_crossings"]["runs"]), 12)


if __name__ == "__main__":
    unittest.main()
