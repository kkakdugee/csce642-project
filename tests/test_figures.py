import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from navigation.evaluate_policy import evaluate_run
from navigation.figures import (
    activity_maps,
    draw_activity,
    draw_diagram,
    draw_paths,
    replay_paths,
)
from navigation.observations import AGENTS
from navigation.pretrain import PretrainingConfig, pretrain
from navigation.train_policy import NavigationConfig, train

STEPS = 8
EPISODES = 3


class FigureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.root = Path(directory.name) / "study"
        cls.figures = Path(directory.name) / "figures"
        config = NavigationConfig(
            n_envs=2,
            n_steps=4,
            batch_size=8,
            n_epochs=1,
            lstm_hidden_size=8,
            max_episode_steps=6,
            holdout_seed=7,
            holdout_count=EPISODES,
        )
        # A tiny copy of the study layout: one tracker and three runs per room.
        for dimensions in (2, 3):
            tracker = cls.root / "rep-1" / f"position-{dimensions}d.pt"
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
                tracker,
            )
            for agent in AGENTS:
                run = cls.root / "rep-1" / f"{dimensions}d-{agent}"
                train(
                    tracker,
                    agent,
                    run,
                    total_steps=STEPS,
                    config=config,
                    save_steps=[STEPS],
                )
                evaluate_run(
                    run,
                    run / "evaluation-held_out.json",
                    split="held_out",
                    count=EPISODES,
                    seed=0,
                )

    def test_replay_matches_the_saved_evaluation_and_rejects_a_changed_one(self):
        run = self.root / "rep-1" / "3d-predicted"
        evaluation_path = run / "evaluation-held_out.json"
        original = evaluation_path.read_text(encoding="utf-8")
        saved = json.loads(original)
        row = next(
            row
            for row in saved["checkpoints"]
            if row["archive"] == f"policy_{STEPS}_steps.zip"
        )

        room = replay_paths(run, STEPS, EPISODES)
        self.assertEqual(room["bounds"], (1.5, 1.5, 1.5))
        self.assertEqual(len(room["paths"]), EPISODES)
        for path, goal, episode in zip(room["paths"], room["goals"], row["episodes"]):
            # A path holds the start and one position per step.
            self.assertEqual(path.shape, (episode["steps"] + 1, 3))
            reached = np.linalg.norm(path[-1] - goal) <= room["goal_radius"]
            self.assertEqual(bool(reached), episode["success"])

        # A record that no longer describes these episodes must stop the figure.
        row["episodes"][0]["steps"] += 1
        evaluation_path.write_text(json.dumps(saved), encoding="utf-8")
        self.addCleanup(evaluation_path.write_text, original, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "replay differs"):
            replay_paths(run, STEPS, EPISODES)

    def test_activity_is_averaged_by_visit_and_empty_where_unvisited(self):
        tracker = self.root / "rep-1" / "position-3d.pt"
        maps = activity_maps(tracker, batches=1, seed=0)
        visits = maps["visits"]
        # One batch is two walks of four steps in a room of 64 positions.
        self.assertEqual(visits.sum(), 8)
        self.assertEqual(maps["hidden"].shape, (4, 4, 4, 5))
        self.assertEqual(maps["place"].shape, (4, 4, 4, 6))
        for name in ("hidden", "place"):
            self.assertTrue(np.isnan(maps[name][visits == 0]).all())
            self.assertTrue(np.isfinite(maps[name][visits > 0]).all())
        # Predicted place-cell activity is a distribution at every visit.
        totals = maps["place"][visits > 0].sum(axis=-1)
        np.testing.assert_allclose(totals, 1.0, rtol=1e-6)

    def test_draws_each_figure_once(self):
        outputs = []
        for dimensions in (2, 3):
            paths = self.figures / f"paths-{dimensions}d.png"
            draw_paths(self.root, dimensions, paths, steps=STEPS, episodes=EPISODES)
            tracker = self.root / "rep-1" / f"position-{dimensions}d.pt"
            activity = self.figures / f"activity-{dimensions}d.png"
            draw_activity(tracker, activity, batches=20)
            outputs.extend((paths, activity))
        diagram = self.figures / "agents.png"
        draw_diagram(diagram)
        outputs.append(diagram)

        for output in outputs:
            self.assertEqual(output.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
        with self.assertRaises(FileExistsError):
            draw_diagram(diagram)


if __name__ == "__main__":
    unittest.main()
