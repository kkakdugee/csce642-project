import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from sb3_contrib import RecurrentPPO

from navigation.observations import AGENTS, make_agent_env
from navigation.pretrain import PretrainingConfig, load_checkpoint, pretrain
from navigation.train_policy import NavigationConfig, train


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

    def test_train_saves_transition_intervals_and_reconstructable_metadata(self):
        output = self.directory / "entrypoint"
        checkpoint = self.checkpoints[2]
        result = train(
            checkpoint,
            "internal",
            output,
            total_steps=9,
            config=self.config,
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


if __name__ == "__main__":
    unittest.main()
