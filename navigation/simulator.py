"""Run a frozen position network in its room and measure spatial activity."""

from pathlib import Path

import numpy as np
import torch

from navigation.envs.room import RoomEnv
from navigation.pretrain import load_checkpoint
from navigation.spatial_maps import spatial_autocorrelation


def _map_values(field):
    """Send missing map bins to the renderer as JSON null."""
    return np.where(np.isfinite(field), field, None).tolist()


class Simulation:
    def __init__(self, checkpoint: Path, seed: int = 0):
        self.model, self.cells, config = load_checkpoint(checkpoint)
        self.env = RoomEnv(
            grid_shape=config.grid_shape,
            step_size=config.step_size,
            goal_radius=config.step_size / 2,
        )
        self.env.action_space.seed(seed)
        self.positions = (
            np.indices(config.grid_shape).reshape(len(config.grid_shape), -1).T
            * config.step_size
        )
        self.place_count = len(self.cells.centers)
        self.unit_count = self.model.recurrent.hidden_size
        self.place_unit = self.grid_unit = self.episode = 0
        self.running = False
        self.show_target = False
        self.layers = {}
        self.target_layer = None
        self.observations = 0
        self._reset(seed)

    def _observe(self):
        # Record all units together so switching the displayed unit uses the same walk.
        layer = self.layers.setdefault(tuple(self.cell[2:]), {})
        xy = tuple(self.cell[:2])
        visits, total = layer.get(xy, (0, 0.0))
        activity = np.concatenate((self.probabilities, self.hidden[0].numpy()))
        layer[xy] = visits + 1, total + activity.astype(np.float64)
        self.observations += 1

    @torch.inference_mode()
    def _reset(self, seed=None):
        _, info = self.env.reset(seed=seed)
        cue = torch.from_numpy(self.cells.encode(info["position"])).unsqueeze(0)
        self.hidden = self.model.initial_state(cue)
        self.episode += 1
        self.finished = False
        self.message = ""
        self.goal = info["goal"].tolist()
        self.actual, self.decoded = [], []
        self._record_step(info["position"], self.model.predict_place_cells(self.hidden))

    @torch.inference_mode()
    def _move(self, action):
        if self.finished:
            return
        obs, _, terminated, truncated, info = self.env.step(action)
        move = torch.from_numpy(obs["displacement"]).unsqueeze(0)
        self.hidden, prediction = self.model.step(move, self.hidden)
        self.finished = terminated or truncated
        self.message = ""
        if terminated:
            self.message = "Goal reached"
        elif truncated:
            self.message = "Step limit reached"
        elif not np.any(obs["displacement"]):
            self.message = "Blocked by wall"
        self._record_step(info["position"], prediction)

    def _record_step(self, position, prediction):
        self.probabilities = prediction[0].numpy()
        decoded = self.cells.decode(self.probabilities, self.positions)
        self.actual.append(position.tolist())
        self.decoded.append(decoded.tolist())
        self.cell = np.rint(position / self.env.step_size).astype(np.intp)
        self.error = float(np.linalg.norm(position - decoded))
        self._observe()

    def _target_slice(self, layer):
        if layer != self.target_layer:
            xy = np.indices(self.env.grid_shape[:2]).transpose(1, 2, 0)
            if layer:
                z = np.full((*xy.shape[:2], 1), layer[0])
                xy = np.concatenate((xy, z), axis=-1)
            self.target_fields = self.cells.encode(xy * self.env.step_size)
            self.target_layer = layer
        return self.target_fields[..., self.place_unit].T

    def _maps(self):
        layer = tuple(self.cell[2:])
        samples = self.layers[layer]
        means = np.full((*self.env.grid_shape[:2], 2), np.nan)
        channels = [self.place_unit, self.place_count + self.grid_unit]
        for xy, (visits, total) in samples.items():
            means[xy] = total[channels] / visits
        predicted, unit = means.T
        target = self._target_slice(layer)
        place = target if self.show_target else predicted
        # Both place views share a probability scale. Recurrent activity is signed.
        pmax = max(float(target.max()), float(np.nanmax(predicted)), 1e-8)
        low, high = float(np.nanmin(unit)), float(np.nanmax(unit))
        if low == high:
            low, high = -1.0, 1.0
        return {
            "coverage": len(samples),
            "placeMap": _map_values(place),
            "unitMap": _map_values(unit),
            "placeSac": _map_values(spatial_autocorrelation(place)),
            "unitSac": _map_values(spatial_autocorrelation(unit)),
            "placeRange": [0.0, pmax],
            "unitRange": [low, high],
        }

    def state(self):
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
            "gridUnit": self.grid_unit,
            "placeCount": self.place_count,
            "gridCount": self.unit_count,
            "showTarget": self.show_target,
            **self._maps(),
        }

    def _validate(self, name, value):
        limits = {
            "move": self.env.action_space.n,
            "place": self.place_count,
            "unit": self.unit_count,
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

    def command(self, name, value=None):
        self._validate(name, value)
        if name == "tick" and self.running:
            if self.finished:
                self._reset()
            else:
                self._move(self.env.action_space.sample())
        elif name == "play":
            self.running = value
        elif name == "new":
            self._reset()
        elif name == "clear":
            self.running = False
            self.show_target = False
            self.layers.clear()
            self.observations = 0
            self._observe()
        elif name == "move":
            self.running = False
            self._move(value)
        elif name == "place":
            self.place_unit = value
        elif name == "unit":
            self.grid_unit = value
        elif name == "target":
            self.show_target = value
        return self.state()
