import copy
import json
import math
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from navigation.observations import AGENTS
from navigation.pretrain import PretrainingConfig
from navigation.report import (
    _select_checkpoints,
    _threshold_crossings,
    _validate_evaluation,
    build_report,
    read_training,
)
from navigation.train_policy import NavigationConfig


class ReportTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / "experiment"
        self.root.mkdir()
        self.output = Path(directory.name) / "report"

    def fixture(self, repetitions=2, kind="main", *, total_steps=16, save_steps=None):
        config = asdict(
            NavigationConfig(
                n_envs=2,
                n_steps=4,
                batch_size=8,
                n_epochs=2,
                max_episode_steps=4,
                holdout_count=4,
            )
        )
        protocol = {
            "kind": kind,
            "total_steps": total_steps,
            "save_every": 8,
            "config": config,
            "evaluation": {
                "split": "development" if kind == "pilot" else "held_out",
                "count": 4,
                "seed": 0,
            },
            "workers": 2,
            "trackers": [],
            "runs": [],
        }
        if save_steps is not None:
            protocol["save_steps"] = save_steps
        for repetition in range(repetitions):
            for dimensions in (2, 3):
                tracker = {
                    "dimensions": dimensions,
                    "repetition": repetition,
                    "path": str(self.root / f"tracker-{dimensions}d-{repetition}.pt"),
                    "config": asdict(
                        PretrainingConfig(
                            grid_shape=(3,) * dimensions, step_size=0.5, seed=repetition
                        )
                    ),
                    "metrics": {"training_seconds": 12.5, "train_steps": 51200},
                }
                protocol["trackers"].append(tracker)
                for agent in AGENTS:
                    run = {
                        "dimensions": dimensions,
                        "agent": agent,
                        "repetition": repetition,
                        "seed": 10000 + 2 * repetition,
                        "checkpoint": tracker["path"],
                        "directory": f"r{repetition}/{dimensions}d-{agent}",
                    }
                    protocol["runs"].append(run)
                    self.write_run(protocol, run, tracker)
        (self.root / "protocol.json").write_text(json.dumps(protocol), encoding="utf-8")
        return protocol

    def write_run(self, protocol, run, tracker):
        directory = self.root / run["directory"]
        directory.mkdir(parents=True)
        last = protocol["total_steps"]
        training = {
            "agent": run["agent"],
            "dimensions": run["dimensions"],
            "requested_steps": last,
            "steps": last,
            "training_seconds": 2.0,
            "steps_per_second": 8.0,
            "policy_parameters": 100,
            "tracker_parameters": 0 if run["agent"] == "rl_only" else 20,
            "trainable_parameters": 100,
            "torch_threads": 1,
            "device": "cpu",
        }
        (directory / "training.json").write_text(json.dumps(training), encoding="utf-8")
        settings = {
            name: protocol["config"][name]
            for name in (
                "goal_radius",
                "max_episode_steps",
                "goal_reward",
                "step_penalty",
                "holdout_seed",
                "holdout_count",
                "n_envs",
                "n_steps",
                "n_epochs",
            )
        }
        settings.update(
            checkpoint=run["checkpoint"],
            agent=run["agent"],
            grid_shape=list(tracker["config"]["grid_shape"]),
            step_size=0.5,
            training_seed=run["seed"],
        )
        outcomes = {
            (0, "internal"): [(True, 1), (True, 2), (False, 4), (False, 4)],
            (1, "internal"): [(True, 1), (True, 1), (True, 2), (True, 2)],
            (0, "predicted"): [(True, 1), (False, 4), (False, 4), (False, 4)],
            (1, "predicted"): [(True, 2), (True, 2), (False, 4), (False, 4)],
        }
        final = outcomes.get((run["repetition"], run["agent"]), [(False, 4)] * 4)
        evaluation = {
            "settings": settings,
            "split": protocol["evaluation"]["split"],
            "task_count": 4,
            "evaluation_seed": 0,
            "deterministic": False,
            "checkpoints": [],
        }
        saved_steps = protocol.get("save_steps", range(8, last + 1, 8))
        saves = [
            (f"policy_{step}_steps.zip", step, (step - 1) // 8 * 2, [(False, 4)] * 4)
            for step in saved_steps
        ]
        saves.append(("policy.zip", last, last // 8 * 2, final))
        for archive, step, updates, episodes in saves:
            evaluation["checkpoints"].append(
                {
                    "archive": archive,
                    "num_timesteps": step,
                    "_n_updates": updates,
                    "success_rate": sum(success for success, _ in episodes) / 4,
                    "mean_steps": sum(steps for _, steps in episodes) / 4,
                    "episodes": [
                        {"success": success, "steps": steps}
                        for success, steps in episodes
                    ],
                }
            )
        path = directory / f"evaluation-{evaluation['split']}.json"
        path.write_text(json.dumps(evaluation), encoding="utf-8")

    def test_two_repetitions_use_final_snapshots_and_paired_sample_deviation(self):
        self.fixture()
        summary = build_report(self.root, self.output)
        self.assertNotIn("saved_threshold_crossings", summary)
        self.assertEqual(len(summary["runs"]), 12)
        self.assertEqual(len(summary["curves"]), 12)
        for run in summary["runs"]:
            self.assertEqual(
                [row["archive"] for row in run["checkpoints"]],
                ["policy_8_steps.zip", "policy.zip"],
            )
            self.assertEqual(run["checkpoints"][-1]["_n_updates"], 4)
            self.assertTrue((self.root / run["evaluation_file"]).is_file())
            self.assertNotIn("episodes", run["checkpoints"][-1])
            expected = 100 if run["agent"] == "rl_only" else 120
            self.assertEqual(run["training"]["total_parameters"], expected)
        row = next(
            row
            for row in summary["curves"]
            if (
                row["dimensions"] == 2
                and row["agent"] == "internal"
                and row["num_timesteps"] == 16
            )
        )
        self.assertEqual(row["success_rate"]["mean"], 0.75)
        self.assertAlmostEqual(row["success_rate"]["sample_sd"], math.sqrt(0.125))
        self.assertEqual(row["mean_steps"]["mean"], 2.125)
        gap = next(
            row
            for row in summary["paired_gaps"]
            if (row["dimensions"] == 2 and row["num_timesteps"] == 16)
        )
        self.assertEqual(
            [row["success_rate"] for row in gap["individual"]], [0.25, 0.5]
        )
        self.assertEqual(gap["success_rate"]["mean"], 0.375)
        self.assertAlmostEqual(gap["success_rate"]["sample_sd"], math.sqrt(0.03125))
        self.assertEqual(gap["mean_steps"]["mean"], -1.0)
        self.assertAlmostEqual(gap["mean_steps"]["sample_sd"], math.sqrt(0.5))
        self.assertEqual(summary["pretraining"][0]["metrics"]["training_seconds"], 12.5)
        self.assertEqual(
            {path.name for path in self.output.iterdir()},
            {
                "summary.json",
                "learning-curves-2d.png",
                "learning-curves-3d.png",
            },
        )
        for path in self.output.glob("*.png"):
            self.assertEqual(path.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            self.assertGreater(path.stat().st_size, 10000)
        self.assertEqual(
            json.loads((self.output / "summary.json").read_text()), summary
        )

    def test_explicit_schedule_uses_final_policy_for_threshold_crossings(self):
        protocol = self.fixture(total_steps=32, save_steps=[8, 24, 32])
        protocol["analysis"] = {"success_threshold": 0.9}
        (self.root / "protocol.json").write_text(json.dumps(protocol), encoding="utf-8")
        for run in protocol["runs"]:
            path = self.root / run["directory"] / "evaluation-held_out.json"
            evaluation = json.loads(path.read_text())
            # The pre-update save at the final step must not create a crossing.
            evaluation["checkpoints"][-2].update(
                success_rate=1.0,
                mean_steps=1.0,
                episodes=[{"success": True, "steps": 1}] * 4,
            )
            path.write_text(json.dumps(evaluation), encoding="utf-8")
        summary = build_report(self.root, self.output)
        for run in summary["runs"]:
            self.assertEqual(
                [
                    (row["archive"], row["num_timesteps"], row["_n_updates"])
                    for row in run["checkpoints"]
                ],
                [
                    ("policy_8_steps.zip", 8, 0),
                    ("policy_24_steps.zip", 24, 4),
                    ("policy.zip", 32, 8),
                ],
            )
        crossings = summary["saved_threshold_crossings"]
        self.assertEqual(crossings["threshold"], 0.9)
        self.assertEqual(len(crossings["runs"]), 12)
        for row in crossings["runs"]:
            observed = row["agent"] == "internal" and row["repetition"] == 1
            self.assertEqual(row["first_saved_steps"], 32 if observed else None)
            self.assertEqual(row["right_censored"], not observed)
            self.assertEqual(row["observed_through"], 32)
        self.assertEqual(len(crossings["paired_gaps"]), 4)
        self.assertTrue(
            all(
                row["internal_minus_predicted"] is None
                for row in crossings["paired_gaps"]
            )
        )

    def test_explicit_schedule_rejects_wrong_counters_and_unaligned_budget(self):
        protocol = self.fixture(repetitions=1, total_steps=32, save_steps=[8, 24, 32])
        run = protocol["runs"][0]
        training = read_training(self.root, protocol, run)
        path = self.root / run["directory"] / "evaluation-held_out.json"
        original = json.loads(path.read_text())
        for field, value in (("_n_updates", 6), ("num_timesteps", 16)):
            invalid = copy.deepcopy(original)
            invalid["checkpoints"][1][field] = value
            with (
                self.subTest(field=field),
                self.assertRaisesRegex(ValueError, "counters"),
            ):
                _select_checkpoints(invalid, training, protocol)
        for save_steps in ([8, 16, 32], [8, 24, 24, 32], [8, 4, 32], [8, 40]):
            invalid = {**protocol, "save_steps": save_steps}
            with self.subTest(save_steps=save_steps), self.assertRaises(ValueError):
                _select_checkpoints(original, training, invalid)
        protocol["total_steps"] = 31
        with self.assertRaisesRegex(ValueError, "whole number of rollouts"):
            read_training(self.root, protocol, run)

    def test_first_threshold_crossing_includes_boundary_and_censors_either_agent(self):
        runs = []
        for dimensions, agent, rates in (
            (2, "internal", [0.89, 0.9, 1.0]),
            (2, "predicted", [0.9, 0.0, 1.0]),
            (2, "rl_only", [0.0, 0.0, 0.89]),
            (3, "internal", [0.1, 0.8, 0.899]),
            (3, "predicted", [0.8, 0.89, 0.9]),
            (3, "rl_only", [0.0, 0.0, 0.0]),
        ):
            runs.append(
                {
                    "dimensions": dimensions,
                    "agent": agent,
                    "repetition": 0,
                    "checkpoints": [
                        {"num_timesteps": step, "success_rate": rate}
                        for step, rate in zip((8, 24, 32), rates, strict=True)
                    ],
                }
            )
        result = _threshold_crossings(runs, [0], 0.9)
        self.assertEqual(
            [row["first_saved_steps"] for row in result["runs"]],
            [24, 8, None, None, 32, None],
        )
        self.assertEqual(
            [row["right_censored"] for row in result["runs"]],
            [False, False, True, True, False, True],
        )
        self.assertEqual(
            [row["internal_minus_predicted"] for row in result["paired_gaps"]],
            [16, None],
        )
        groups = {
            (row["dimensions"], row["agent"]): row["first_saved_steps"]
            for row in result["groups"]
        }
        self.assertEqual(groups[2, "internal"], {"mean": 24, "sample_sd": None})
        for row in runs[1]["checkpoints"]:
            row["success_rate"] = 0.8
        result = _threshold_crossings(runs, [0], 0.9)
        self.assertIsNone(result["paired_gaps"][0]["internal_minus_predicted"])

    def test_crossing_summaries_require_all_repetitions_to_cross(self):
        runs = []
        for repetition in (0, 1):
            for dimensions in (2, 3):
                for agent in AGENTS:
                    censored = (dimensions, agent, repetition) == (3, "predicted", 1)
                    runs.append(
                        {
                            "dimensions": dimensions,
                            "agent": agent,
                            "repetition": repetition,
                            "checkpoints": [
                                {
                                    "num_timesteps": 8,
                                    "success_rate": 0.9 if repetition == 0 else 0.0,
                                },
                                {
                                    "num_timesteps": 16,
                                    "success_rate": 0.8 if censored else 0.9,
                                },
                            ],
                        }
                    )
        result = _threshold_crossings(runs, [0, 1], 0.9)
        self.assertEqual(len(result["runs"]), 12)
        self.assertEqual(len(result["groups"]), 6)
        for group in result["groups"]:
            statistics = group["first_saved_steps"]
            if (group["dimensions"], group["agent"]) == (3, "predicted"):
                self.assertEqual(statistics, {"mean": None, "sample_sd": None})
            else:
                self.assertEqual(statistics["mean"], 12)
                self.assertAlmostEqual(statistics["sample_sd"], math.sqrt(32))
        noncrossers = [row for row in result["runs"] if row["right_censored"]]
        self.assertEqual(len(noncrossers), 1)
        self.assertIsNone(noncrossers[0]["first_saved_steps"])
        self.assertEqual(
            [row["internal_minus_predicted"] for row in result["paired_gaps"]],
            [0, 0, 0, None],
        )

    def test_pilot_has_no_fabricated_standard_deviation_and_protects_outputs(self):
        self.fixture(repetitions=1, kind="pilot")
        summary = build_report(self.root, self.output)
        self.assertEqual(summary["kind"], "pilot")
        self.assertEqual(summary["split"], "development")
        self.assertIn("development", summary["scope"])
        for row in summary["curves"] + summary["paired_gaps"]:
            self.assertIsNone(row["success_rate"]["sample_sd"])
            self.assertIsNone(row["mean_steps"]["sample_sd"])
        before = {path.name: path.read_bytes() for path in self.output.iterdir()}
        with self.assertRaises(FileExistsError):
            build_report(self.root, self.output)
        self.assertEqual(
            {path.name: path.read_bytes() for path in self.output.iterdir()}, before
        )

    def test_rejects_missing_duplicate_or_unmatched_repetitions(self):
        protocol = self.fixture()
        missing = copy.deepcopy(protocol)
        missing["runs"].pop()
        duplicate = copy.deepcopy(protocol)
        duplicate["runs"].append(duplicate["runs"][0])
        overlapping = copy.deepcopy(protocol)
        for run in overlapping["runs"][6:]:
            run["seed"] = 10001
        wrong_tracker = copy.deepcopy(protocol)
        wrong_tracker["runs"][0]["checkpoint"] = "different.pt"
        shared_tracker = copy.deepcopy(protocol)
        shared_tracker["trackers"][2]["path"] = shared_tracker["trackers"][0]["path"]
        for name, invalid in (
            ("missing", missing),
            ("duplicate", duplicate),
            ("overlap", overlapping),
            ("wrong tracker", wrong_tracker),
            ("reused tracker", shared_tracker),
        ):
            with self.subTest(name=name):
                (self.root / "protocol.json").write_text(
                    json.dumps(invalid), encoding="utf-8"
                )
                with self.assertRaises(ValueError):
                    build_report(self.root, self.output)
                self.assertFalse(self.output.exists())

    def test_rejects_mismatched_metadata_progress_and_episode_counts(self):
        protocol = self.fixture()
        path = self.root / protocol["runs"][0]["directory"] / "evaluation-held_out.json"
        original = json.loads(path.read_text())
        settings = copy.deepcopy(original)
        settings["settings"]["holdout_seed"] += 1
        progress = copy.deepcopy(original)
        progress["checkpoints"][-1]["_n_updates"] -= 1
        episodes = copy.deepcopy(original)
        episodes["checkpoints"][-1]["episodes"].pop()
        aggregates = copy.deepcopy(original)
        aggregates["checkpoints"][-1]["success_rate"] = 0.0
        missing = copy.deepcopy(original)
        missing["checkpoints"].pop(0)
        for name, invalid in (
            ("settings", settings),
            ("updates", progress),
            ("episodes", episodes),
            ("aggregates", aggregates),
            ("missing archive", missing),
        ):
            with self.subTest(name=name):
                path.write_text(json.dumps(invalid), encoding="utf-8")
                with self.assertRaises(ValueError):
                    build_report(self.root, self.output)
                self.assertFalse(self.output.exists())

    def test_progress_reward_must_match_with_legacy_zero_default(self):
        self.fixture(repetitions=1, kind="pilot")
        protocol = json.loads((self.root / "protocol.json").read_text())
        run, tracker = protocol["runs"][0], protocol["trackers"][0]
        path = self.root / run["directory"] / "evaluation-development.json"
        evaluation = json.loads(path.read_text())
        for planned, saved, valid in (
            (None, None, True),
            (0.0, None, True),
            (None, 0.0, True),
            (0.05, 0.05, True),
            (0.05, None, False),
            (None, 0.05, False),
            (0.05, 0.01, False),
        ):
            with self.subTest(planned=planned, saved=saved):
                for target, value in (
                    (protocol["config"], planned),
                    (evaluation["settings"], saved),
                ):
                    target.pop("progress_reward", None)
                    if value is not None:
                        target["progress_reward"] = value
                if valid:
                    _validate_evaluation(evaluation, protocol, run, tracker)
                else:
                    with self.assertRaisesRegex(ValueError, "settings disagree"):
                        _validate_evaluation(evaluation, protocol, run, tracker)


if __name__ == "__main__":
    unittest.main()
