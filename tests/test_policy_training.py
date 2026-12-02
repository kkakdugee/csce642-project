import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, call, patch

import numpy as np
import torch
from sb3_contrib import RecurrentPPO

from navigation.evaluate_policy import evaluate_archive, evaluate_episodes, evaluate_run
from navigation.observations import AGENTS, make_agent_env
from navigation.pretrain import PretrainingConfig, load_checkpoint, pretrain
from navigation.train_policy import NavigationConfig, train, validate_save_steps


class PolicyTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.directory = Path(directory.name)
        cls.config = NavigationConfig(
            n_envs=2,
            n_steps=4,
            batch_size=8,
            n_epochs=1,
            lstm_hidden_size=8,
            max_episode_steps=2,
            holdout_seed=17,
            holdout_count=4,
        )
        torch.set_num_threads(cls.config.torch_threads)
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
                    train_batches=2,
                    validation_batches=1,
                ),
                path,
            )
            cls.checkpoints[dimensions] = path

    def test_all_conditions_update_policy_freeze_tracker_and_reload(self):
        for dimensions, checkpoint in self.checkpoints.items():
            saved_tracker, _, _ = load_checkpoint(checkpoint)
            for agent in AGENTS:
                with self.subTest(dimensions=dimensions, agent=agent):
                    model = self.config.build_model(checkpoint, agent)
                    env = model.get_env()
                    self.addCleanup(env.close)
                    before = {
                        name: parameter.detach().clone()
                        for name, parameter in model.policy.named_parameters()
                    }
                    model.learn(total_timesteps=8)
                    self.assertEqual(model.num_timesteps, 8)
                    self.assertTrue(
                        any(
                            not torch.equal(parameter, before[name])
                            for name, parameter in model.policy.named_parameters()
                        )
                    )
                    self.assertTrue(
                        all(
                            torch.isfinite(parameter).all()
                            for parameter in model.policy.parameters()
                        )
                    )
                    for tracker in env.get_attr("model"):
                        if agent == "rl_only":
                            self.assertIsNone(tracker)
                            continue
                        self.assertFalse(tracker.training)
                        for name, parameter in tracker.named_parameters():
                            self.assertFalse(parameter.requires_grad)
                            self.assertIsNone(parameter.grad)
                            torch.testing.assert_close(
                                parameter,
                                saved_tracker.state_dict()[name],
                                rtol=0,
                                atol=0,
                            )

                    observation = env.reset()
                    _, state = model.predict(
                        observation,
                        episode_start=np.ones(2, dtype=bool),
                        deterministic=True,
                    )
                    self.assertTrue(any(np.any(part) for part in state))
                    expected_action, expected_state = model.predict(
                        observation,
                        state=state,
                        episode_start=np.zeros(2, dtype=bool),
                        deterministic=True,
                    )
                    path = self.directory / f"policy-{dimensions}d-{agent}.zip"
                    model.save(path)
                    restored = RecurrentPPO.load(path, device="cpu")
                    self.assertEqual(restored.navigation, model.navigation)
                    action, restored_state = restored.predict(
                        observation,
                        state=state,
                        episode_start=np.zeros(2, dtype=bool),
                        deterministic=True,
                    )
                    np.testing.assert_array_equal(action, expected_action)
                    np.testing.assert_allclose(
                        restored_state, expected_state, rtol=0, atol=0
                    )

    def test_episode_start_clears_carried_policy_state(self):
        model = self.config.build_model(self.checkpoints[2], "rl_only")
        env = model.get_env()
        self.addCleanup(env.close)
        observation = env.reset()
        starts = np.ones(2, dtype=bool)
        expected_action, fresh_state = model.predict(
            observation, episode_start=starts, deterministic=True
        )
        _, carried_state = model.predict(
            observation,
            state=fresh_state,
            episode_start=np.zeros(2, dtype=bool),
            deterministic=True,
        )
        self.assertTrue(any(np.any(part) for part in carried_state))
        action, reset_state = model.predict(
            observation,
            state=carried_state,
            episode_start=starts,
            deterministic=True,
        )
        np.testing.assert_array_equal(action, expected_action)
        np.testing.assert_allclose(reset_state, fresh_state, rtol=0, atol=0)

    def test_vector_env_preserves_terminal_observations_and_timeout_flags(self):
        config = replace(self.config, max_episode_steps=1)
        model = config.build_model(self.checkpoints[2], "rl_only")
        env = model.get_env()
        self.addCleanup(env.close)
        env.set_options(
            [
                {"start_cell": [0, 0], "goal_cell": [1, 0]},
                {"start_cell": [0, 0], "goal_cell": [3, 3]},
            ]
        )
        initial = env.reset()
        observation, rewards, dones, infos = env.step(np.array([0, 0]))
        np.testing.assert_array_equal(dones, [True, True])
        np.testing.assert_allclose(rewards, [0.99, -0.01])
        self.assertFalse(infos[0]["TimeLimit.truncated"])
        self.assertTrue(infos[0]["is_success"])
        self.assertTrue(infos[1]["TimeLimit.truncated"])
        self.assertFalse(infos[1]["is_success"])
        np.testing.assert_array_equal(observation["previous_action"], [4, 4])
        self.assertTrue(np.all(observation["start_cue"].sum(axis=1) > 0))
        for index, info in enumerate(infos):
            terminal = info["terminal_observation"]
            self.assertEqual(terminal["previous_action"], 0)
            np.testing.assert_array_equal(terminal["start_cue"], np.zeros(6))
            np.testing.assert_array_equal(terminal["goal"], initial["goal"][index])
            np.testing.assert_array_equal(terminal["displacement"], [0.5, 0])

    def test_evaluation_scores_endings_and_resets_memory(self):
        env = make_agent_env(self.checkpoints[2], "rl_only", max_episode_steps=2)
        self.addCleanup(env.close)
        tasks = [((0, 0), (distance, 0)) for distance in (1, 2, 3)]
        calls = []

        def predict(observation, *, state, episode_start, deterministic):
            calls.append((state, bool(episode_start[0]), deterministic))
            return 0, len(calls)

        model = Mock()
        model.predict.side_effect = predict
        with patch.object(env, "reset", wraps=env.reset) as reset:
            result = evaluate_episodes(model, env, tasks, seed=11)
        self.assertEqual(
            reset.call_args_list,
            [
                call(options={"start_cell": start, "goal_cell": goal})
                for start, goal in tasks
            ],
        )
        self.assertEqual(
            calls,
            [
                (None, True, False),
                (None, True, False),
                (2, False, False),
                (None, True, False),
                (4, False, False),
            ],
        )
        self.assertEqual(
            result["episodes"],
            [
                {"success": True, "steps": 1},
                {"success": True, "steps": 2},
                {"success": False, "steps": 2},
            ],
        )
        self.assertEqual(result["success_rate"], 2 / 3)
        self.assertEqual(result["mean_steps"], 5 / 3)
        with self.assertRaises(ValueError):
            evaluate_episodes(model, env, [], seed=11)

    def test_evaluation_repeats_and_preserves_weights_in_all_conditions(self):
        for dimensions, checkpoint in self.checkpoints.items():
            for agent in AGENTS:
                with self.subTest(dimensions=dimensions, agent=agent):
                    model = self.config.build_model(checkpoint, agent)
                    self.addCleanup(model.get_env().close)
                    env = make_agent_env(**model.navigation)
                    self.addCleanup(env.close)
                    modules = [model.policy]
                    if env.model is not None:
                        modules.append(env.model)
                    before = [
                        {
                            name: value.clone()
                            for name, value in module.state_dict().items()
                        }
                        for module in modules
                    ]
                    tasks = env.unwrapped.task_pairs(2)
                    first = evaluate_episodes(model, env, tasks, seed=23)
                    second = evaluate_episodes(model, env, tasks, seed=23)
                    self.assertEqual(first, second)
                    for module, saved in zip(modules, before, strict=True):
                        for name, value in module.state_dict().items():
                            torch.testing.assert_close(
                                value, saved[name], rtol=0, atol=0
                            )

                    path = self.directory / f"evaluate-{dimensions}d-{agent}.zip"
                    model.save(path)
                    archive_bytes = path.read_bytes()
                    settings, row = evaluate_archive(
                        path, split="held_out", count=2, seed=23
                    )
                    self.assertEqual(row["episodes"], first["episodes"])
                    self.assertEqual(settings["grid_shape"], [4] * dimensions)
                    self.assertEqual(
                        settings["holdout_count"], self.config.holdout_count
                    )
                    self.assertEqual(settings["holdout_seed"], self.config.holdout_seed)
                    self.assertEqual(path.read_bytes(), archive_bytes)

    def test_evaluation_requires_recorded_holdout_and_matching_run_settings(self):
        run = self.directory / "evaluation-refusals"
        run.mkdir()
        model = self.config.build_model(self.checkpoints[2], "internal")
        self.addCleanup(model.get_env().close)
        model.save(run / "policy.zip")
        for split, count in (("held_out", 0), ("held_out", 5), ("unknown", 1)):
            with self.subTest(split=split, count=count), self.assertRaises(ValueError):
                evaluate_archive(run / "policy.zip", split=split, count=count, seed=0)

        model.navigation["max_episode_steps"] = 3
        model.save(run / "policy_8_steps.zip")
        output = run / "results.json"
        with self.assertRaisesRegex(ValueError, "different training/environment"):
            evaluate_run(run, output, split="held_out", count=1, seed=0)
        self.assertFalse(output.exists())

        del model.navigation["holdout_seed"]
        del model.navigation["holdout_count"]
        legacy = self.directory / "legacy.zip"
        model.save(legacy)
        with self.assertRaisesRegex(ValueError, "no training holdout"):
            evaluate_archive(legacy, split="held_out", count=1, seed=0)
        settings, row = evaluate_archive(legacy, split="development", count=1, seed=0)
        self.assertEqual(settings["holdout_count"], 0)
        self.assertEqual(len(row["episodes"]), 1)

    def test_train_saves_transition_intervals_and_reconstructable_metadata(self):
        output = self.directory / "entrypoint"
        checkpoint = self.checkpoints[2]
        config = replace(self.config, progress_reward=0.05)
        result = train(
            checkpoint,
            "internal",
            output,
            total_steps=9,
            config=config,
            save_every=3,
        )
        self.assertEqual(result["requested_steps"], 9)
        self.assertEqual(result["steps"], 16)
        self.assertEqual(result["dimensions"], 2)
        self.assertGreater(result["policy_parameters"], 0)
        self.assertEqual(result["policy_parameters"], result["trainable_parameters"])
        self.assertGreater(result["tracker_parameters"], 0)
        self.assertGreater(result["training_seconds"], 0)
        self.assertGreater(result["steps_per_second"], 0)
        self.assertEqual(json.loads((output / "training.json").read_text()), result)
        progress = [
            json.loads(line)
            for line in (output / "progress.json").read_text().splitlines()
        ]
        self.assertEqual([row["time/total_timesteps"] for row in progress], [8, 16])
        self.assertEqual(
            {path.name for path in output.glob("*.zip")},
            {"policy.zip", *(f"policy_{step}_steps.zip" for step in (4, 8, 12, 16))},
        )
        periodic = RecurrentPPO.load(output / "policy_4_steps.zip", device="cpu")
        self.assertEqual(periodic.num_timesteps, 4)
        final = RecurrentPPO.load(output / "policy.zip", device="cpu")
        self.assertEqual(final.num_timesteps, 16)
        self.assertEqual(
            final.navigation,
            {
                "checkpoint": str(checkpoint.resolve()),
                "agent": "internal",
                "goal_radius": self.config.goal_radius,
                "max_episode_steps": self.config.max_episode_steps,
                "goal_reward": self.config.goal_reward,
                "step_penalty": self.config.step_penalty,
                "holdout_seed": self.config.holdout_seed,
                "holdout_count": self.config.holdout_count,
                "progress_reward": config.progress_reward,
            },
        )
        restored_env = make_agent_env(**final.navigation)
        self.addCleanup(restored_env.close)
        observation, _ = restored_env.reset(seed=self.config.seed)
        action, _ = final.predict(
            observation, episode_start=np.ones(1, dtype=bool), deterministic=True
        )
        self.assertTrue(restored_env.action_space.contains(action))

        saved_policy = (output / "policy.zip").read_bytes()
        with self.assertRaises(FileExistsError):
            train(
                checkpoint,
                "internal",
                output,
                total_steps=8,
                config=self.config,
            )
        self.assertEqual((output / "policy.zip").read_bytes(), saved_policy)

        evaluation_path = output / "evaluation.json"
        evaluation = evaluate_run(
            output, evaluation_path, split="held_out", count=2, seed=5
        )
        self.assertEqual(
            [
                (row["num_timesteps"], row["_n_updates"])
                for row in evaluation["checkpoints"]
            ],
            [(4, 0), (8, 0), (12, 1), (16, 1), (16, 2)],
        )
        self.assertEqual(json.loads(evaluation_path.read_text()), evaluation)
        repeated = evaluate_run(
            output, output / "repeat.json", split="held_out", count=2, seed=5
        )
        self.assertEqual(repeated, evaluation)
        saved_results = evaluation_path.read_bytes()
        with self.assertRaises(FileExistsError):
            evaluate_run(output, evaluation_path, split="held_out", count=2, seed=5)
        self.assertEqual(evaluation_path.read_bytes(), saved_results)

    def test_train_saves_irregular_rollout_checkpoints_before_updates(self):
        output = self.directory / "scheduled"
        result = train(
            self.checkpoints[2],
            "internal",
            output,
            total_steps=32,
            config=self.config,
            save_every=2,
            save_steps=[8, 24, 32],
        )
        self.assertEqual(result["steps"], 32)
        self.assertEqual(
            {path.name for path in output.glob("*.zip")},
            {
                "policy.zip",
                "policy_8_steps.zip",
                "policy_24_steps.zip",
                "policy_32_steps.zip",
            },
        )
        evaluation = evaluate_run(
            output, output / "evaluation.json", split="held_out", count=2, seed=5
        )
        self.assertEqual(
            [
                (row["num_timesteps"], row["_n_updates"])
                for row in evaluation["checkpoints"]
            ],
            [(8, 0), (24, 2), (32, 3), (32, 4)],
        )

    def test_train_rejects_invalid_checkpoint_schedules_before_starting(self):
        invalid = [
            ([], 32),
            ([0, 8], 32),
            ([-8, 8], 32),
            ([8, 8], 32),
            ([16, 8], 32),
            ([4, 8], 32),
            ([8, 40], 32),
            ([8.0], 32),
            ([True], 32),
            (["8"], 32),
            ([8], 0),
            ([8], 31),
            ([8], 32.0),
        ]
        output = self.directory / "invalid-schedule"
        with patch.object(NavigationConfig, "build_model") as build_model:
            for save_steps, total_steps in invalid:
                with (
                    self.subTest(save_steps=save_steps, total_steps=total_steps),
                    self.assertRaises(ValueError),
                ):
                    train(
                        self.checkpoints[2],
                        "internal",
                        output,
                        total_steps=total_steps,
                        config=self.config,
                        save_steps=save_steps,
                    )
            build_model.assert_not_called()
        self.assertFalse(output.exists())
        self.assertEqual(validate_save_steps([8, 24], 32, 8), (8, 24))
        for rollout in (0, -8, 8.0, True):
            with self.subTest(rollout=rollout), self.assertRaises(ValueError):
                validate_save_steps([8], 32, rollout)

    def test_train_preserves_logs_from_an_interrupted_run(self):
        output = self.directory / "interrupted"
        output.mkdir()
        progress = output / "progress.json"
        progress.write_text('{"time/total_timesteps": 8}\n')
        with self.assertRaises(FileExistsError):
            train(
                self.checkpoints[2],
                "internal",
                output,
                total_steps=8,
                config=self.config,
            )
        self.assertEqual(progress.read_text(), '{"time/total_timesteps": 8}\n')

    def test_coordinate_control_trains_reloads_and_uses_development_pairs(self):
        output = self.directory / "coordinates"
        metrics = train(
            self.checkpoints[3],
            "coordinates",
            output,
            total_steps=8,
            config=self.config,
            save_every=8,
        )
        self.assertEqual(metrics["tracker_parameters"], 0)
        model = RecurrentPPO.load(output / "policy.zip", device="cpu")
        self.assertEqual(model.navigation["agent"], "coordinates")
        env = make_agent_env(**model.navigation)
        self.addCleanup(env.close)
        offset = self.config.holdout_count
        tasks = env.unwrapped.task_pairs(offset + 2)[offset:]
        expected = evaluate_episodes(model, env, tasks, seed=23)
        evaluation = evaluate_run(
            output,
            output / "evaluation-development.json",
            split="development",
            count=2,
            seed=23,
        )
        self.assertEqual(
            evaluation["checkpoints"][-1]["episodes"], expected["episodes"]
        )
        self.assertEqual(evaluation["settings"]["holdout_count"], offset)
        self.assertEqual(
            evaluation["settings"]["holdout_seed"], self.config.holdout_seed
        )


if __name__ == "__main__":
    unittest.main()
