"""A bounded 2D/3D room with fixed-distance axial movement.

This environment exposes displacement and previous action. AgentObservation
builds policy inputs from those measurements and the reset cues. Coordinates
in ``info`` are privileged: they support cue encoding, targets and evaluation.
"""

import math
import operator

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.error import ResetNeeded

from navigation.envs.movement import move_cell


class RoomEnv(gym.Env):
    """Navigate on a spatial grid with whole-move boundary rejection.

    ``grid_shape`` counts positions per axis, including both boundaries.
    Coordinates run from zero to ``(grid_shape - 1) * step_size``. ``goal_radius``
    is inclusive and uses those physical units. Each move costs ``step_penalty``;
    entering the goal adds ``goal_reward``. Success takes precedence when it
    coincides with ``max_episode_steps``. Defaults are development settings,
    not an experimental protocol.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        grid_shape: tuple[int, ...] = (11, 11),
        step_size: float = 1.0,
        goal_radius: float = 0.25,
        max_episode_steps: int = 100,
        goal_reward: float = 1.0,
        step_penalty: float = 0.01,
        holdout_seed: int = 0,
        holdout_count: int = 0,
        progress_reward: float = 0.0,
    ):
        super().__init__()
        # The grid determines valid cell indices and the number of action axes.
        self.grid_shape = tuple(operator.index(n) for n in grid_shape)
        dimensions = len(self.grid_shape)
        if dimensions not in (2, 3):
            raise ValueError("grid_shape must have two or three axes.")
        if min(self.grid_shape) < 2:
            raise ValueError(
                "Each grid_shape entry must be an integer of at least two."
            )

        self.step_size = float(step_size)
        displacement_space = spaces.Box(
            -self.step_size,
            self.step_size,
            shape=(dimensions,),
            dtype=np.float32,
        )
        # Check the value after Gymnasium converts it to the observation dtype.
        step_as_float32 = displacement_space.high[0]
        if not 0 < step_as_float32 < np.inf:
            raise ValueError(
                "step_size must be finite, positive and representable in float32."
            )

        bounds = (np.asarray(self.grid_shape) - 1) * self.step_size
        if not np.all(np.isfinite(bounds)):
            raise ValueError("Room bounds must be finite.")
        if not 0 < goal_radius < np.linalg.norm(bounds):
            raise ValueError(
                "goal_radius must be positive and smaller than the room diagonal."
            )

        self.max_episode_steps = operator.index(max_episode_steps)
        if isinstance(max_episode_steps, bool) or self.max_episode_steps < 1:
            raise ValueError("max_episode_steps must be a positive integer.")
        if not 0 < goal_reward < np.inf:
            raise ValueError("goal_reward must be finite and positive.")
        if not (0 <= step_penalty < np.inf and 0 <= progress_reward < np.inf):
            raise ValueError(
                "step_penalty and progress_reward must be finite and nonnegative."
            )
        self.goal_radius = float(goal_radius)
        self.goal_reward = float(goal_reward)
        self.step_penalty = float(step_penalty)
        self.progress_reward = float(progress_reward)
        self.holdout_seed = holdout_seed
        self.holdout_count = holdout_count
        self._held_out_tasks = set(self.task_pairs(holdout_count))
        if holdout_count:
            # Require at least one valid pair to remain available for training.
            self.task_pairs(holdout_count + 1)

        self.action_space = spaces.Discrete(2 * dimensions)
        # One extra previous-action value marks reset, before any action exists.
        self.observation_space = spaces.Dict(
            {
                "displacement": displacement_space,
                "previous_action": spaces.Discrete(self.action_space.n + 1),
            }
        )
        self._needs_reset = True

    def reset(self, *, seed=None, options=None):
        """Start navigation; optional start_cell/goal_cell are integer grid indices.

        Reset is the cue/setup boundary. It consumes no movement, reward or
        navigation steps. AgentObservation encodes and stores the goal first,
        then initialize its tracker from the returned starting position.
        Supplying both cells permits reserved evaluation pairs; sampling either
        cell excludes them.
        """
        super().reset(seed=seed)
        options = {} if options is None else options
        unknown_options = options.keys() - {"start_cell", "goal_cell"}
        if unknown_options:
            raise ValueError(
                "Supported reset options are 'start_cell' and 'goal_cell'."
            )
        start = self._parse_cell(options.get("start_cell"))
        goal = self._parse_cell(options.get("goal_cell"))
        self._cell, self._goal_cell = self._sample_task(start, goal)
        self._elapsed_steps = 0
        self._needs_reset = False
        observation = {
            "displacement": np.zeros(len(self.grid_shape), dtype=np.float32),
            "previous_action": int(self.action_space.n),
        }
        return observation, self._info(False)

    def step(self, action):
        """Attempt one axial move, then compute goal success and episode limits."""
        if self._needs_reset:
            raise ResetNeeded(
                "Call reset() before stepping or after an episode finishes."
            )
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action: {action!r}")
        action = int(action)
        next_cell = move_cell(self._cell, action, self.grid_shape)
        # Diagnostic reward in cell units, including the goal-entry move.
        # This changes the training objective; it is not policy-invariant shaping.
        progress = (
            np.abs(self._cell - self._goal_cell).sum()
            - np.abs(next_cell - self._goal_cell).sum()
        )
        cell_displacement = next_cell - self._cell
        displacement = cell_displacement * self.step_size
        displacement = displacement.astype(np.float32)
        self._cell = next_cell
        self._elapsed_steps += 1

        terminated = self._at_goal(self._cell, self._goal_cell)
        # Reaching the goal on the final allowed step counts as success.
        truncated = self._elapsed_steps >= self.max_episode_steps and not terminated
        self._needs_reset = terminated or truncated

        goal_bonus = 0.0
        if terminated:
            goal_bonus = self.goal_reward
        reward = goal_bonus - self.step_penalty + self.progress_reward * int(progress)

        observation = {"displacement": displacement, "previous_action": action}
        return observation, reward, terminated, truncated, self._info(terminated)

    def _parse_cell(self, cell):
        """Validate an optional integer cell supplied through reset options."""
        if cell is None:
            return None
        coordinates = [operator.index(n) for n in cell]
        cell = np.array(coordinates, dtype=np.int64)
        if cell.shape != (len(self.grid_shape),):
            raise ValueError("Cell must have one integer index per axis.")
        if np.any(cell < 0) or np.any(cell >= self.grid_shape):
            raise ValueError("Cell lies outside the room.")
        return cell

    def _at_goal(self, cell, goal):
        """Use the same inclusive radius for task sampling and goal entry."""
        distance = np.linalg.norm((cell - goal) * self.step_size)
        # Decimal step sizes can put a boundary point just outside the radius.
        return bool(
            distance <= self.goal_radius
            or np.isclose(distance, self.goal_radius, rtol=1e-12, atol=0)
        )

    def task_pairs(self, count):
        """Generate a stable prefix of unique valid ordered cell pairs.

        A fresh local generator leaves episode sampling untouched. Rejection
        sampling is capped at max(1000, 100 * count) draws, so crowded holdouts
        or nearly impossible goal radii fail without enumerating all pairs.
        """
        if isinstance(count, (bool, np.bool_)) or isinstance(
            self.holdout_seed, (bool, np.bool_)
        ):
            raise ValueError(
                "holdout_seed and task count must be nonnegative integers."
            )
        count = operator.index(count)
        seed = operator.index(self.holdout_seed)
        if count < 0 or seed < 0:
            raise ValueError(
                "holdout_seed and task count must be nonnegative integers."
            )
        cells = math.prod(self.grid_shape)
        if count > cells * (cells - 1):
            raise ValueError("Task count exceeds the number of distinct-cell pairs.")
        if count == 0:
            return []

        rng = np.random.default_rng(seed)
        pairs, seen = [], set()
        for _ in range(max(1000, 100 * count)):
            start = rng.integers(self.grid_shape)
            goal = rng.integers(self.grid_shape)
            pair = (tuple(start.tolist()), tuple(goal.tolist()))
            if pair in seen or self._at_goal(start, goal):
                continue
            seen.add(pair)
            pairs.append(pair)
            if len(pairs) == count:
                return pairs
        raise ValueError(
            "Could not generate enough distinct valid task pairs within the "
            "sampling limit; reduce the task count or goal radius."
        )

    def _sample_task(self, start, goal):
        """Sample valid positions outside the holdout unless both are explicit."""
        both_fixed = start is not None and goal is not None
        max_sampling_attempts = 1000
        attempts = 1 if both_fixed else max_sampling_attempts
        for _ in range(attempts):
            # Preserve start-then-goal draw order for reproducible seeded tasks.
            start_cell = start
            if start_cell is None:
                start_cell = self.np_random.integers(self.grid_shape)

            goal_cell = goal
            if goal_cell is None:
                goal_cell = self.np_random.integers(self.grid_shape)

            pair = (tuple(start_cell), tuple(goal_cell))
            if not self._at_goal(start_cell, goal_cell) and (
                both_fixed or pair not in self._held_out_tasks
            ):
                return start_cell, goal_cell
        raise ValueError(
            "Could not select an allowed start/goal pair. Use a smaller radius, "
            "fewer held-out pairs, or provide separated explicit positions."
        )

    def _info(self, is_success):
        """Expose physical coordinates for cues and evaluation, not policy input."""
        return {
            "position": self._cell.astype(np.float64) * self.step_size,
            "goal": self._goal_cell.astype(np.float64) * self.step_size,
            "elapsed_steps": self._elapsed_steps,
            "is_success": is_success,
        }
