import tempfile
import unittest
from pathlib import Path

import numpy as np

from navigation.pretrain import PretrainingConfig, pretrain
from navigation.simulator import Simulation


class SimulationTests(unittest.TestCase):
    def test_live_maps_record_moves_and_clear_at_the_current_position(self):
        config = PretrainingConfig(
            grid_shape=(3, 5),
            step_size=0.25,
            n_cells=4,
            hidden_size=5,
            batch_size=2,
            sequence_length=4,
            train_batches=1,
            validation_batches=1,
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.pt"
            pretrain(config, path)
            sim = Simulation(path)
        sim.env.max_episode_steps = 1
        before = sim.command("tick")  # The simulator starts paused.
        self.assertFalse(before["running"])
        self.assertEqual(before["elapsed"], 0)
        self.assertEqual(before["observations"], 1)
        self.assertEqual(before["coverage"], 1)
        self.assertNotIn("sampleSteps", before)
        for key in ("placeMap", "unitMap"):
            self.assertEqual(np.shape(before[key]), (5, 3))
            self.assertEqual(sum(row.count(None) for row in before[key]), 14)
        for key in ("placeSac", "unitSac"):
            self.assertTrue(all(value is None for row in before[key] for value in row))

        # Switching to a neuron after a move reveals its earlier measurement, too.
        start_x, y = np.rint(np.array(before["actual"][-1]) / config.step_size).astype(
            int
        )
        direction = 1 if start_x == 0 else -1
        start_unit = sim.hidden[0, 2].item()
        sim.command("move", 0 if direction == 1 else 1)
        after = sim.command("place", 1)
        units = sim.command("unit", 2)
        x = start_x + direction
        np.testing.assert_array_equal(
            after["actual"][-1], np.array([x, y]) * config.step_size
        )
        self.assertEqual(after["placeMap"][y][start_x], before["probabilities"][1])
        self.assertEqual(after["placeMap"][y][x], after["probabilities"][1])
        self.assertEqual(units["unitMap"][y][start_x], start_unit)
        self.assertEqual(units["unitMap"][y][x], sim.hidden[0, 2].item())
        self.assertEqual(units["observations"], 2)

        target = sim.command("target", True)
        yy, xx = np.indices((5, 3))
        coordinates = np.stack((xx, yy), axis=-1) * config.step_size
        np.testing.assert_allclose(
            target["placeMap"], sim.cells.encode(coordinates)[..., 1]
        )
        self.assertEqual(target["coverage"], 2)
        sim.command("play", True)
        self.assertEqual(sim.command("tick")["observations"], 3)  # Automatic reset.
        restarted = sim.command("new")
        self.assertEqual(restarted["observations"], 4)
        self.assertGreaterEqual(restarted["coverage"], 2)
        cleared = sim.command("clear")
        self.assertFalse(cleared["running"])
        self.assertFalse(cleared["showTarget"])
        self.assertEqual(cleared["observations"], 1)
        self.assertEqual(cleared["coverage"], 1)
        self.assertEqual(cleared["actual"], restarted["actual"])
        x, y = np.rint(np.array(cleared["actual"][-1]) / config.step_size).astype(int)
        self.assertEqual(cleared["placeMap"][y][x], cleared["probabilities"][1])
        self.assertEqual(cleared["unitMap"][y][x], sim.hidden[0, 2].item())
        for key in ("placeMap", "unitMap"):
            self.assertEqual(sum(row.count(None) for row in cleared[key]), 14)
