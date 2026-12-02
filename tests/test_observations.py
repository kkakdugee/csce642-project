import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from navigation.envs.room import RoomEnv
from navigation.observations import AGENTS, AgentObservation, make_agent_env
from navigation.pretrain import PretrainingConfig, load_checkpoint, pretrain


def task(dimensions, start=(0, 1, 0), goal=(2, 3, 1)):
    return {"start_cell": start[:dimensions], "goal_cell": goal[:dimensions]}


def walk(dimensions):
    """Move along x, then the last axis; the final two moves hit its wall."""
    back = 2 * dimensions - 1
    return (0, 0, 1, back - 1, back, back, back)


class AgentObservationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.paths = {}
        for dimensions in (2, 3):
            config = PretrainingConfig(
                grid_shape=(4,) * dimensions,
                step_size=0.5,
                n_cells=6,
                hidden_size=5,
                batch_size=2,
                sequence_length=4,
                train_batches=2,
                validation_batches=1,
            )
            cls.paths[dimensions] = Path(directory.name) / f"{dimensions}d.pt"
            pretrain(config, cls.paths[dimensions])

    def rollout(self, env, options, actions):
        """Return each observation and the room's own outputs for one walk."""
        observation, info = env.reset(options=options)
        observations, outcomes = [], [info["elapsed_steps"]]
        for action in (*actions, None):
            self.assertTrue(env.observation_space.contains(observation))
            observations.append(copy.deepcopy(observation))
            # Returned arrays must not expose the stored goal or tracker memory.
            for value in observation.values():
                if isinstance(value, np.ndarray):
                    value.fill(9)
            if action is not None:
                observation, *outcome, info = env.step(action)
                outcomes.append((*outcome, info["elapsed_steps"]))
        return observations, outcomes

    def room_rollout(self, dimensions):
        """Walk the bare room and encode its two cues with the saved place cells."""
        model, cells, config = load_checkpoint(self.paths[dimensions])
        room = RoomEnv(grid_shape=config.grid_shape, step_size=config.step_size)
        measured, outcomes = self.rollout(room, task(dimensions), walk(dimensions))
        start_and_goal = np.array(list(task(dimensions).values()))
        start_cue, goal_cue = cells.encode(start_and_goal * config.step_size)
        return model, measured, outcomes, start_cue, goal_cue

    def test_observation_spaces(self):
        for dimensions, path in self.paths.items():
            for agent, width in zip(AGENTS, (5, 6, 6), strict=True):
                with self.subTest(dimensions=dimensions, agent=agent):
                    space = make_agent_env(path, agent).observation_space
                    shapes = {key: part.shape for key, part in space.items()}
                    expected = {"previous_action": (), "goal": (width,)}
                    if agent == "rl_only":
                        expected["start_cue"] = (6,)
                        expected["displacement"] = (dimensions,)
                    else:
                        expected["location"] = (width,)
                    self.assertEqual(shapes, expected)
                    self.assertEqual(space["previous_action"].n, 2 * dimensions + 1)

    def test_tracker_agents_follow_the_pretraining_procedure(self):
        for dimensions, path in self.paths.items():
            model, measured, room_outcomes, *cues = self.room_rollout(dimensions)
            moves = np.stack([step["displacement"] for step in measured[1:]])
            cues = torch.from_numpy(np.stack(cues))
            with torch.no_grad():
                activity, predictions = model(cues[:1], torch.from_numpy(moves)[None])
                start_state, goal_state = model.initial_state(cues)
                start_code, goal_code = model.predict_place_cells(
                    torch.stack((start_state, goal_state))
                )
            expected = {
                "internal": (start_state, activity[0], goal_state),
                "predicted": (start_code, predictions[0], goal_code),
            }
            for agent, (first, later, stored_goal) in expected.items():
                with self.subTest(dimensions=dimensions, agent=agent):
                    env = make_agent_env(path, agent)
                    observations, outcomes = self.rollout(
                        env, task(dimensions), walk(dimensions)
                    )
                    # Cues take no navigation steps and leave rewards unchanged.
                    self.assertEqual(outcomes, room_outcomes)
                    locations = torch.cat((first[None], later)).numpy()
                    for step, observation in enumerate(observations):
                        # Movement reaches the policy only through the tracker.
                        self.assertEqual(
                            set(observation), {"location", "previous_action", "goal"}
                        )
                        np.testing.assert_allclose(
                            observation["location"], locations[step], atol=1e-6
                        )
                        np.testing.assert_allclose(
                            observation["goal"], stored_goal.numpy(), atol=1e-6
                        )
                        self.assertEqual(
                            observation["previous_action"],
                            measured[step]["previous_action"],
                        )
                    weights = env.model.state_dict()
                    for name, saved in model.state_dict().items():
                        torch.testing.assert_close(weights[name], saved, rtol=0, atol=0)
                    self.assertFalse(
                        any(p.requires_grad for p in env.model.parameters())
                    )
                    self.assertFalse(env.model.training)

    def test_rl_only_agent_gets_the_start_cue_once_then_measured_moves(self):
        for dimensions, path in self.paths.items():
            with self.subTest(dimensions=dimensions):
                _, measured, room_outcomes, start_cue, goal_cue = self.room_rollout(
                    dimensions
                )
                env = make_agent_env(path, "rl_only")
                observations, outcomes = self.rollout(
                    env, task(dimensions), walk(dimensions)
                )
                self.assertEqual(outcomes, room_outcomes)
                self.assertIsNone(env.model)
                for step, observation in enumerate(observations):
                    expected = {
                        **measured[step],
                        "start_cue": start_cue if step == 0 else np.zeros(6),
                        "goal": goal_cue,
                    }
                    self.assertEqual(set(observation), set(expected))
                    for key, value in expected.items():
                        np.testing.assert_array_equal(observation[key], value)

    def test_reset_clears_the_episode_and_replaces_the_goal(self):
        for dimensions, path in self.paths.items():
            first, actions = task(dimensions), walk(dimensions)
            other = task(dimensions, start=(3, 3, 3), goal=(0, 0, 0))
            for agent in AGENTS:
                with self.subTest(dimensions=dimensions, agent=agent):
                    env = make_agent_env(path, agent, max_episode_steps=len(actions))
                    fresh, _ = self.rollout(env, first, actions)
                    earlier, _ = self.rollout(env, other, actions=(1, 3))
                    repeated, outcomes = self.rollout(env, first, actions)
                    self.assertEqual(outcomes[0], 0)
                    *_, truncated, elapsed_steps = outcomes[-1]
                    self.assertTrue(truncated)
                    self.assertEqual(elapsed_steps, len(actions))
                    for before, after in zip(fresh, repeated, strict=True):
                        for key in before:
                            np.testing.assert_array_equal(before[key], after[key])
                    self.assertFalse(
                        np.array_equal(earlier[0]["goal"], fresh[0]["goal"])
                    )

                    # A different goal alone must not change the first observation.
                    moved, _ = env.reset(
                        options={**first, "goal_cell": other["goal_cell"]}
                    )
                    for key in set(moved) - {"goal"}:
                        np.testing.assert_array_equal(moved[key], fresh[0][key])
                    self.assertFalse(np.array_equal(moved["goal"], fresh[0]["goal"]))

    def test_rejects_unknown_agent(self):
        _, cells, config = load_checkpoint(self.paths[2])
        room = RoomEnv(grid_shape=config.grid_shape, step_size=config.step_size)
        with self.assertRaises(ValueError):
            AgentObservation(room, "oracle", cells)

    def test_coordinate_control_matches_room_without_using_tracker_or_cells(self):
        _, _, config = load_checkpoint(self.paths[3])
        settings = {"max_episode_steps": len(walk(3))}
        room = RoomEnv(
            grid_shape=config.grid_shape, step_size=config.step_size, **settings
        )
        self.addCleanup(room.close)
        # Only geometry is available: any encoder/tracker use would fail.
        with patch(
            "navigation.observations.load_checkpoint", return_value=(None, None, config)
        ):
            env = make_agent_env(self.paths[3], "coordinates", **settings)
        self.addCleanup(env.close)
        self.assertIsNone(env.model)
        self.assertNotIn("coordinates", AGENTS)
        for options in (task(3), task(3, start=(3, 3, 3), goal=(0, 0, 0))):
            observation, info = env.reset(options=options)
            measured, expected_info = room.reset(options=options)
            for action in (None, *walk(3)):
                if action is not None:
                    observation, *outcome, info = env.step(action)
                    measured, *expected_outcome, expected_info = room.step(action)
                    self.assertEqual(outcome, expected_outcome)
                self.assertTrue(env.observation_space.contains(observation))
                self.assertEqual(
                    set(observation), {"location", "goal", "previous_action"}
                )
                self.assertEqual(
                    observation["previous_action"], measured["previous_action"]
                )
                for key, source in (("location", "position"), ("goal", "goal")):
                    np.testing.assert_array_equal(
                        observation[key], expected_info[source].astype(np.float32)
                    )
                    observation[key].fill(9)
                    info[source].fill(9)


if __name__ == "__main__":
    unittest.main()
