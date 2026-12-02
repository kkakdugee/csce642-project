"""Policy observations for the three study agents and a coordinate diagnostic."""

from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces

from navigation.envs.room import RoomEnv
from navigation.pretrain import load_checkpoint

AGENTS = ("internal", "predicted", "rl_only")


class AgentObservation(gym.Wrapper):
    """Replace room measurements with one agent condition's policy inputs.

    reset() handles both cues before the first navigation step. The goal cue is
    encoded and stored for the episode; the tracker, or the RL-only observation,
    then starts from the starting-location cue. Every observation repeats the
    stored goal, so a recurrent policy clears its own memory at each reset()
    without losing it. Coordinates in ``info`` remain privileged.
    """

    def __init__(self, env, agent, cells, model=None):
        super().__init__(env)
        if agent not in AGENTS:
            raise ValueError(f"agent must be one of {AGENTS}.")
        room_space = env.observation_space
        n_cells = len(cells.centers)
        place_code_space = spaces.Box(0, 1, (n_cells,), np.float32)

        if agent == "rl_only":
            # This policy integrates displacement without a pretrained tracker.
            model = None
            observation_parts = {
                "previous_action": room_space["previous_action"],
                "goal": place_code_space,
                "start_cue": place_code_space,
                "displacement": room_space["displacement"],
            }
        else:
            # Policy training must not update the pretrained position network.
            model.eval()
            model.requires_grad_(False)
            if agent == "internal":
                hidden_size = model.recurrent.hidden_size
                feature_space = spaces.Box(-1, 1, (hidden_size,), np.float32)
            else:
                feature_space = place_code_space

            # Current location and stored goal use the same representation.
            observation_parts = {
                "previous_action": room_space["previous_action"],
                "goal": feature_space,
                "location": feature_space,
            }

        self.agent = agent
        self.cells = cells
        self.model = model
        self.observation_space = spaces.Dict(observation_parts)

    def _cue_state(self, cue):
        """Start tracker memory from a cue, as position-network training does."""
        return self.model.initial_state(torch.from_numpy(cue)[None])

    def _features(self, state):
        """Extract this agent's location code from a single-item tracker batch."""
        if self.agent == "predicted":
            state = self.model.predict_place_cells(state)
        # Do not let a caller mutate the tensor holding tracker memory.
        return state[0].numpy().copy()

    def _observation(self, room, start_cue=None):
        """Combine the stored goal with current measurements or tracker features."""
        observation = {
            "previous_action": room["previous_action"],
            "goal": self._goal.copy(),
        }
        if self.model is None:
            # RL-only receives the starting cue once, then zeros on later steps.
            if start_cue is None:
                start_cue = np.zeros_like(self._goal)
            observation["start_cue"] = start_cue
            observation["displacement"] = room["displacement"]
        else:
            observation["location"] = self._features(self._state)
        return observation

    @torch.no_grad()
    def reset(self, *, seed=None, options=None):
        """Store the goal cue, then start navigation from the location cue."""
        room, info = self.env.reset(seed=seed, options=options)
        goal_cue = self.cells.encode(info["goal"])
        start_cue = self.cells.encode(info["position"])
        if self.model is None:
            self._goal = goal_cue
        else:
            # Store the goal first; the start cue then replaces tracker memory.
            self._goal = self._features(self._cue_state(goal_cue))
            self._state = self._cue_state(start_cue)
        return self._observation(room, start_cue), info

    @torch.no_grad()
    def step(self, action):
        """Advance the room and update the frozen tracker from measured movement."""
        room, reward, terminated, truncated, info = self.env.step(action)
        if self.model is not None:
            move = torch.from_numpy(room["displacement"])[None]
            self._state, _ = self.model.step(move, self._state)
        observation = self._observation(room)
        return observation, reward, terminated, truncated, info


class CoordinateObservation(gym.Wrapper):
    """Diagnostic only: expose true coordinates without place cells or a tracker."""

    def __init__(self, env):
        super().__init__(env)
        self.model = None
        bounds = ((np.asarray(env.grid_shape) - 1) * env.step_size).astype(np.float32)
        coordinates = spaces.Box(np.zeros_like(bounds), bounds, dtype=np.float32)
        self.observation_space = spaces.Dict(
            {
                "location": coordinates,
                "goal": coordinates,
                "previous_action": env.observation_space["previous_action"],
            }
        )

    def _observation(self, room, info):
        return {
            "location": info["position"].astype(np.float32),
            "goal": info["goal"].astype(np.float32),
            "previous_action": room["previous_action"],
        }

    def reset(self, *, seed=None, options=None):
        room, info = self.env.reset(seed=seed, options=options)
        return self._observation(room, info), info

    def step(self, action):
        room, reward, terminated, truncated, info = self.env.step(action)
        return self._observation(room, info), reward, terminated, truncated, info


def make_agent_env(checkpoint: Path, agent: str, **room_settings) -> gym.Wrapper:
    """Build the checkpoint's room and wrap it for one agent condition."""
    model, cells, config = load_checkpoint(checkpoint)
    env = RoomEnv(
        grid_shape=config.grid_shape, step_size=config.step_size, **room_settings
    )
    if agent == "coordinates":
        return CoordinateObservation(env)
    return AgentObservation(env, agent, cells, model)
