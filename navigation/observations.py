"""Goal memory and policy observations for the three navigation agents."""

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
        room = env.observation_space
        code = spaces.Box(0, 1, (len(cells.centers),), np.float32)
        parts = {"previous_action": room["previous_action"], "goal": code}
        if agent == "rl_only":
            model = None
            parts |= {"start_cue": code, "displacement": room["displacement"]}
        else:
            model.eval().requires_grad_(False)
            if agent == "internal":
                hidden_size = model.recurrent.hidden_size
                code = spaces.Box(-1, 1, (hidden_size,), np.float32)
            parts |= {"location": code, "goal": code}
        self.agent, self.cells, self.model = agent, cells, model
        self.observation_space = spaces.Dict(parts)

    def _cue_state(self, cue):
        """Start tracker memory from a cue, as position-network training does."""
        return self.model.initial_state(torch.from_numpy(cue)[None])

    def _features(self, state):
        if self.agent == "predicted":
            state = self.model.predict_place_cells(state)
        return state[0].numpy().copy()

    def _observation(self, room, start_cue=None):
        observation = {
            "previous_action": room["previous_action"],
            "goal": self._goal.copy(),
        }
        if self.model is None:
            if start_cue is None:
                start_cue = np.zeros_like(self._goal)
            observation["start_cue"] = start_cue
            observation["displacement"] = room["displacement"]
        else:
            observation["location"] = self._features(self._state)
        return observation

    @torch.no_grad()
    def reset(self, *, seed=None, options=None):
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
        room, reward, terminated, truncated, info = self.env.step(action)
        if self.model is not None:
            move = torch.from_numpy(room["displacement"])[None]
            self._state, _ = self.model.step(move, self._state)
        return self._observation(room), reward, terminated, truncated, info


def make_agent_env(checkpoint: Path, agent: str, **room_settings) -> AgentObservation:
    """Build the checkpoint's room and wrap it for one agent condition."""
    model, cells, config = load_checkpoint(checkpoint)
    env = RoomEnv(
        grid_shape=config.grid_shape, step_size=config.step_size, **room_settings
    )
    return AgentObservation(env, agent, cells, model)
