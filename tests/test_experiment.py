import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from navigation.experiment import main, prepare_pilot, run_pilot
from navigation.pretrain import PretrainingConfig, pretrain
from navigation.report import build_report
from navigation.train_policy import NavigationConfig


class ExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.directory = Path(directory.name)
        torch.set_num_threads(1)
        cls.checkpoints = {}
        for dimensions in (2, 3):
            path = cls.directory / f"position-{dimensions}d.pt"
            pretrain(
                PretrainingConfig(
                    grid_shape=(4,) * dimensions,
                    step_size=0.5,
                    n_cells=6,
                    hidden_size=5,
                    batch_size=2,
                    sequence_length=4,
                    train_batches=1,
                    validation_batches=1,
                ),
                path,
            )
            cls.checkpoints[dimensions] = path
        cls.config = NavigationConfig(
            seed=100,
            n_envs=2,
            n_steps=4,
            batch_size=8,
            n_epochs=1,
            lstm_hidden_size=8,
            max_episode_steps=2,
            holdout_seed=7,
            holdout_count=3,
        )

    def test_cli_records_entropy_setting_before_launch(self):
        arguments = [
            "experiment",
            "--tracker-2d",
            str(self.checkpoints[2]),
            "--tracker-3d",
            str(self.checkpoints[3]),
            "--output",
            str(self.directory / "cli"),
            "--ent-coef",
            "0.01",
            "--holdout-count",
            "3",
            "--episodes",
            "2",
        ]
        with (
            patch("sys.argv", arguments),
            patch("navigation.experiment.run_pilot") as launch,
            patch("builtins.print"),
        ):
            main()
        path = launch.call_args.args[0]
        protocol = json.loads(path.read_text())
        self.assertEqual(protocol["config"]["ent_coef"], 0.01)
        self.assertEqual(protocol["config"]["seed"], 10000)
        self.assertEqual(protocol["config"]["holdout_count"], 3)

    def test_protocol_is_saved_before_runs_and_protected_from_overwrite(self):
        output = self.directory / "prepare"
        path = prepare_pilot(
            output,
            self.checkpoints,
            config=self.config,
            total_steps=16,
            save_every=8,
            evaluation_count=2,
        )
        saved = path.read_bytes()
        protocol = json.loads(saved)
        self.assertEqual(
            protocol["evaluation"], {"split": "development", "count": 2, "seed": 0}
        )
        self.assertEqual(len(protocol["runs"]), 6)
        self.assertEqual({run["seed"] for run in protocol["runs"]}, {100})
        for run in protocol["runs"]:
            self.assertFalse((output / run["directory"]).exists())
            self.assertEqual(
                Path(run["checkpoint"]), self.checkpoints[run["dimensions"]]
            )
        with self.assertRaises(FileExistsError):
            prepare_pilot(
                output,
                self.checkpoints,
                config=self.config,
                total_steps=16,
                save_every=8,
                evaluation_count=2,
            )
        self.assertEqual(path.read_bytes(), saved)

    def test_preflight_rejects_overlap_and_nonmatching_budgets(self):
        previous = self.directory / "previous.json"
        previous.write_text(
            json.dumps(
                {
                    "settings": {
                        "grid_shape": [4, 4],
                        "step_size": 0.5,
                        "goal_radius": 0.25,
                        "holdout_seed": 7,
                        "holdout_count": 0,
                    },
                    "split": "development",
                    "task_count": 1,
                }
            )
        )
        output = self.directory / "overlap"
        with self.assertRaisesRegex(ValueError, "overlap"):
            prepare_pilot(
                output,
                self.checkpoints,
                config=self.config,
                total_steps=16,
                save_every=8,
                evaluation_count=2,
                previous_evaluations=[previous],
            )
        self.assertFalse(output.exists())
        for steps, interval in ((0, 8), (9, 8), (16, 7), (24, 16)):
            with (
                self.subTest(steps=steps, interval=interval),
                self.assertRaises(ValueError),
            ):
                prepare_pilot(
                    output,
                    self.checkpoints,
                    config=self.config,
                    total_steps=steps,
                    save_every=interval,
                    evaluation_count=2,
                )
        self.assertFalse(output.exists())

    def test_spawned_workers_complete_a_tiny_matched_pilot_and_report(self):
        root = self.directory / "integration"
        path = prepare_pilot(
            root,
            self.checkpoints,
            config=self.config,
            total_steps=8,
            save_every=8,
            evaluation_count=1,
            workers=2,
        )
        protocol = run_pilot(path)
        self.assertEqual(len(protocol["execution"]["runs"]), 6)
        for run in protocol["runs"]:
            directory = root / run["directory"]
            metrics = json.loads((directory / "training.json").read_text())
            self.assertEqual(metrics["steps"], 8)
            progress = [
                json.loads(line)
                for line in (directory / "progress.json").read_text().splitlines()
            ]
            self.assertEqual(progress[-1]["time/total_timesteps"], 8)
            evaluation = json.loads(
                (directory / "evaluation-development.json").read_text()
            )
            self.assertEqual(evaluation["split"], "development")
            self.assertEqual(len(evaluation["checkpoints"]), 2)
            self.assertEqual(evaluation["settings"]["holdout_count"], 3)
        reused_root = self.directory / "reuse"
        reused_root.mkdir()
        for run in protocol["runs"][1:]:
            run["directory"] = f"../integration/{run['directory']}"
            run["reuse"] = True
        reused_path = reused_root / "protocol.json"
        reused_path.write_text(json.dumps(protocol), encoding="utf-8")
        reused = run_pilot(reused_path)
        self.assertEqual(len(reused["execution"]["runs"]), 1)
        self.assertEqual(reused["execution"]["runs"][0]["run"], "2d-internal")
        report = self.directory / "report"
        summary = build_report(reused_root, report)
        self.assertEqual(len(summary["runs"]), 6)
        self.assertTrue((report / "summary.json").is_file())
        self.assertTrue((report / "learning-curves-2d.png").is_file())
        self.assertTrue((report / "learning-curves-3d.png").is_file())


if __name__ == "__main__":
    unittest.main()
