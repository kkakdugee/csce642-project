import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from navigation.place_cells import PlaceCells
from navigation.pretrain import PretrainingConfig, load_checkpoint, pretrain
from navigation.trajectories import generate_batch


class PretrainingTests(unittest.TestCase):
    def test_validation_positions_align_with_cues_moves_and_targets(self):
        cells = PlaceCells(centers=[[0, 0], [0.9, 0.1], [0.1, 0.9]], sigma=0.4)
        batch = generate_batch(
            grid_shape=(5, 5),
            step_size=0.25,
            place_cells=cells,
            batch_size=3,
            sequence_length=6,
            rng=np.random.default_rng(7),
            include_positions=True,
        )
        positions = batch["positions"]
        moves = batch["displacements"]
        start = positions[:, 0] - moves[:, 0]
        np.testing.assert_allclose(cells.encode(start), batch["initial_code"])
        np.testing.assert_array_equal(np.diff(positions, axis=1), moves[:, 1:])
        np.testing.assert_allclose(cells.encode(positions), batch["targets"])

    def test_reloaded_checkpoint_reproduces_held_out_metrics(self):
        for dimensions in (2, 3):
            with (
                self.subTest(dimensions=dimensions),
                tempfile.TemporaryDirectory() as tmp,
            ):
                config = PretrainingConfig(
                    grid_shape=(3,) * dimensions,
                    step_size=0.5,
                    n_cells=5,
                    sigma=0.3,
                    hidden_size=7,
                    batch_size=2,
                    sequence_length=3,
                    train_batches=2,
                    validation_batches=3,
                    learning_rate=0.01,
                    seed=17,
                )
                path = Path(tmp) / "checkpoint.pt"
                metrics = pretrain(config, path)
                model, cells, loaded_config = load_checkpoint(path)
                self.assertEqual(loaded_config, config)
                self.assertEqual(cells.sigma, config.sigma)
                initial_weights = config.build_model().readout.weight
                self.assertFalse(torch.equal(model.readout.weight, initial_weights))
                self.assertEqual(metrics["train_steps"], 12)
                self.assertEqual(metrics["validation_steps"], 18)

                # Replay the held-out walks independently of the trainer.
                center_seed, _, validation_seed = np.random.SeedSequence(17).spawn(3)
                expected_cells = PlaceCells.sample(
                    n_cells=5,
                    bounds=[1] * dimensions,
                    sigma=0.3,
                    rng=np.random.default_rng(center_seed),
                )
                np.testing.assert_array_equal(cells.centers, expected_cells.centers)
                rng = np.random.default_rng(validation_seed)
                losses, errors, cue_errors = [], [], []
                positions = (
                    np.indices(config.grid_shape).reshape(dimensions, -1).T
                    * config.step_size
                )
                for _ in range(config.validation_batches):
                    batch = generate_batch(
                        grid_shape=config.grid_shape,
                        step_size=config.step_size,
                        place_cells=expected_cells,
                        batch_size=config.batch_size,
                        sequence_length=config.sequence_length,
                        rng=rng,
                        include_positions=True,
                    )
                    cue = torch.from_numpy(batch["initial_code"])
                    moves = torch.from_numpy(batch["displacements"])
                    with torch.no_grad():
                        _, prediction = model(cue, moves)
                        cue_prediction = model.predict_place_cells(
                            model.initial_state(cue)
                        )
                    probabilities = prediction.numpy()
                    decoded = cells.decode(probabilities, positions)
                    errors.append(np.linalg.norm(decoded - batch["positions"], axis=-1))
                    losses.append(-(batch["targets"] * np.log(probabilities)).sum(-1))
                    starts = batch["positions"][:, 0] - batch["displacements"][:, 0]
                    cue_decoded = cells.decode(cue_prediction.numpy(), positions)
                    cue_errors.append(np.linalg.norm(cue_decoded - starts, axis=-1))

                self.assertAlmostEqual(metrics["validation_loss"], np.mean(losses), 5)
                self.assertAlmostEqual(
                    metrics["mean_position_error"], np.mean(errors), 5
                )
                self.assertAlmostEqual(
                    metrics["final_position_error"],
                    np.array(errors)[:, :, -1].mean(),
                    5,
                )
                self.assertAlmostEqual(
                    metrics["cue_position_error"], np.mean(cue_errors), 5
                )
                self.assertEqual(metrics["position_decoder"], "candidate_kl")
                self.assertIsInstance(model.recurrent, torch.nn.GRU)

    def test_legacy_rnn_checkpoint_preserves_predictions(self):
        config = PretrainingConfig(
            grid_shape=(3, 3), n_cells=3, hidden_size=5, recurrent_type="rnn"
        )
        model = config.build_model()
        cells = PlaceCells(centers=[[0, 0], [0.9, 0.1], [0.1, 0.9]], sigma=1)
        cue = torch.from_numpy(cells.encode([[0, 0]]))
        moves = torch.tensor([[[1.0, 0.0], [0.0, 0.0], [0.0, 1.0]]])
        with torch.no_grad():
            expected = model(cue, moves)
        settings = asdict(config)
        del settings["recurrent_type"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy.pt"
            torch.save(
                {
                    "config": settings,
                    "model_state": model.state_dict(),
                    "centers": torch.from_numpy(cells.centers.copy()),
                },
                path,
            )
            loaded, population, loaded_config = load_checkpoint(path)
            self.assertEqual(loaded_config.recurrent_type, "rnn")
            np.testing.assert_array_equal(population.centers, cells.centers)
            with torch.no_grad():
                torch.testing.assert_close(loaded(cue, moves), expected)
