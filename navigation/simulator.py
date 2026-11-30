"""Run a frozen position network in its room and measure spatial activity."""

from pathlib import Path

import numpy as np
import torch

from navigation.envs.movement import grid_positions
from navigation.envs.room import RoomEnv
from navigation.pretrain import load_checkpoint
from navigation.spatial_maps import spatial_autocorrelation


def _map_values(field):
    """Send missing map bins to the renderer as JSON null."""
    return np.where(np.isfinite(field), field, None).tolist()


class Simulation:
    """Track one room episode and accumulate activity maps across episodes.

    Starting a new episode keeps measurements; clearing maps records the current
    position again. Commands and state snapshots use the browser's JSON format.
    """

    def __init__(self, checkpoint: Path, seed: int = 0):
        self.model, self.cells, config = load_checkpoint(checkpoint)
        self.env = RoomEnv(
            grid_shape=config.grid_shape,
            step_size=config.step_size,
            goal_radius=config.step_size / 2,
        )
        self.env.action_space.seed(seed)
        self.positions = grid_positions(config.grid_shape, config.step_size)
        self.place_count = len(self.cells.centers)
        self.hidden_count = self.model.recurrent.hidden_size
        self.place_unit = 0
        self.hidden_unit = 0
        self.episode = 0
        self.running = False
        self.show_target = False
        # Each height (() in 2D, (z,) in 3D) holds {(x, y): (visits, activity sum)}.
        self.layers = {}
        self.target_layer = None
        self.observations = 0
        self._reset(seed)

    def _observe(self):
        """Accumulate all place-cell and hidden-unit activity at the current bin."""
        # Record all units together so switching the displayed unit uses the same walk.
        layer = self.layers.setdefault(tuple(self.grid_cell[2:]), {})
        xy = tuple(self.grid_cell[:2])
        visits, total = layer.get(xy, (0, 0.0))
        # Place-cell outputs come first, followed by recurrent hidden activity.
        activity = np.concatenate((self.probabilities, self.hidden[0].numpy()))
        layer[xy] = visits + 1, total + activity.astype(np.float64)
        self.observations += 1

    @torch.inference_mode()
    def _reset(self, seed=None):
        """Start an episode from a cue while retaining earlier map measurements."""
        _, info = self.env.reset(seed=seed)
        cue = torch.from_numpy(self.cells.encode(info["position"])).unsqueeze(0)
        self.hidden = self.model.initial_state(cue)
        self.episode += 1
        self.finished = False
        self.message = ""
        self.goal = info["goal"].tolist()
        self.actual = []
        self.decoded = []
        prediction = self.model.predict_place_cells(self.hidden)
        self._record_step(info["position"], prediction)

    @torch.inference_mode()
    def _move(self, action):
        """Attempt a room move and feed its measured displacement to the tracker."""
        if self.finished:
            return
        observation, _, terminated, truncated, info = self.env.step(action)
        move = torch.from_numpy(observation["displacement"]).unsqueeze(0)
        self.hidden, prediction = self.model.step(move, self.hidden)
        self.finished = terminated or truncated
        self.message = ""
        if terminated:
            self.message = "Goal reached"
        elif truncated:
            self.message = "Step limit reached"
        elif not np.any(observation["displacement"]):
            self.message = "Blocked by wall"
        self._record_step(info["position"], prediction)

    def _record_step(self, position, prediction):
        """Append physical positions and measure activity at the resulting cell."""
        self.probabilities = prediction[0].numpy()
        decoded = self.cells.decode(self.probabilities, self.positions)
        self.actual.append(position.tolist())
        self.decoded.append(decoded.tolist())
        self.grid_cell = np.rint(position / self.env.step_size).astype(np.intp)
        self.error = float(np.linalg.norm(position - decoded))
        self._observe()

    def _target_slice(self, layer):
        """Return the selected cell's target field, caching all cells per height."""
        if layer != self.target_layer:
            grid_coordinates = np.indices(self.env.grid_shape[:2]).transpose(1, 2, 0)
            if layer:
                z_coordinates = np.full((*grid_coordinates.shape[:2], 1), layer[0])
                grid_coordinates = np.concatenate(
                    (grid_coordinates, z_coordinates), axis=-1
                )
            physical_positions = grid_coordinates * self.env.step_size
            self.target_fields = self.cells.encode(physical_positions)
            self.target_layer = layer
        # Stored axes are (x, y, cell); the browser expects rows of y, columns of x.
        return self.target_fields[..., self.place_unit].T

    def _maps(self):
        """Build the selected XY maps, correlations and display ranges."""
        layer = tuple(self.grid_cell[2:])
        samples = self.layers[layer]
        means = np.full((*self.env.grid_shape[:2], 2), np.nan)
        # Hidden activity follows place-cell outputs in each recorded sample.
        channels = [self.place_unit, self.place_count + self.hidden_unit]
        for xy, (visits, total) in samples.items():
            means[xy] = total[channels] / visits
        # (x, y, channel) becomes (channel, y, x) for browser row-major maps.
        predicted, hidden_activity = means.T
        target = self._target_slice(layer)
        place = target if self.show_target else predicted

        # Both place views share a probability scale. Recurrent activity is signed.
        # The current bin is always recorded, so both measured maps contain data.
        target_max = float(target.max())
        predicted_max = float(np.nanmax(predicted))
        place_max = max(target_max, predicted_max, 1e-8)
        hidden_min = float(np.nanmin(hidden_activity))
        hidden_max = float(np.nanmax(hidden_activity))
        if hidden_min == hidden_max:
            hidden_min = -1.0
            hidden_max = 1.0

        return {
            "coverage": len(samples),
            "placeMap": _map_values(place),
            "unitMap": _map_values(hidden_activity),
            "placeSac": _map_values(spatial_autocorrelation(place)),
            "unitSac": _map_values(spatial_autocorrelation(hidden_activity)),
            "placeRange": [0.0, place_max],
            "unitRange": [hidden_min, hidden_max],
        }

    def state(self):
        """Build a browser frame; legacy gridUnit/gridCount keys mean hidden units."""
        return {
            "shape": list(self.env.grid_shape),
            "step": self.env.step_size,
            "actual": self.actual.copy(),
            "decoded": self.decoded.copy(),
            "goal": self.goal,
            "centers": self.cells.centers.tolist(),
            "probabilities": self.probabilities.tolist(),
            "running": self.running,
            "episode": self.episode,
            "elapsed": len(self.actual) - 1,
            "maxSteps": self.env.max_episode_steps,
            "error": self.error,
            "message": self.message,
            "observations": self.observations,
            "placeUnit": self.place_unit,
            "gridUnit": self.hidden_unit,
            "placeCount": self.place_count,
            "gridCount": self.hidden_count,
            "showTarget": self.show_target,
            **self._maps(),
        }

    def _validate(self, name, value):
        """Check command names and types before changing simulation state."""
        limits = {
            "move": self.env.action_space.n,
            "place": self.place_count,
            "unit": self.hidden_count,
        }
        if not isinstance(name, str):
            raise ValueError("Expected a command name.")
        if name in limits:
            if type(value) is not int or not 0 <= value < limits[name]:
                raise ValueError(
                    f"{name} must be an integer from 0 to {limits[name] - 1}."
                )
        elif name in ("play", "target"):
            if type(value) is not bool:
                raise ValueError(f"{name} expects a boolean.")
        elif name not in ("tick", "new", "clear") or value is not None:
            raise ValueError("Unknown command or unexpected value.")

    def _tick(self):
        """Advance playback, starting a new episode after the previous one ends."""
        if self.running:
            if self.finished:
                self._reset()
            else:
                self._move(self.env.action_space.sample())

    def _clear_maps(self):
        """Pause, return to measured maps and restart measurements at this position."""
        self.running = False
        self.show_target = False
        self.layers.clear()
        self.observations = 0
        # _maps requires the current layer to contain at least one observation.
        self._observe()

    def command(self, name, value=None):
        """Apply one validated browser command and return the resulting frame."""
        self._validate(name, value)
        if name == "tick":
            self._tick()
        elif name == "play":
            self.running = value
        elif name == "new":
            self._reset()
        elif name == "clear":
            self._clear_maps()
        elif name == "move":
            self.running = False
            self._move(value)
        elif name == "place":
            self.place_unit = value
        elif name == "unit":
            self.hidden_unit = value
        elif name == "target":
            self.show_target = value
        return self.state()
