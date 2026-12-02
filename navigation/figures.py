"""Draw policy paths, position-network activity maps and the agent diagram."""

import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from matplotlib import colormaps
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Patch, Rectangle
from sb3_contrib import RecurrentPPO

from navigation.evaluate_policy import evaluate_episodes
from navigation.observations import AGENTS, make_agent_env
from navigation.pretrain import load_checkpoint
from navigation.report import AGENT_COLORS, AGENT_LABELS

# The figures illustrate one training run of the study.
REPETITION = 1
# Saved policy shown for each room, in training steps.
PATH_STEPS = {2: 8192, 3: 12288}
# The first held-out start and goal pairs, in their recorded order.
PATH_EPISODES = 5
# Random walks behind the activity maps.
ACTIVITY_SEED = 0
ACTIVITY_BATCHES = 1000

INK = "#283f41"
WIRE = "#7d8f90"
UNVISITED = "0.8"


class PathRecorder(gym.Wrapper):
    """Keep each episode's positions and goal without changing the environment."""

    def __init__(self, env):
        super().__init__(env)
        self.paths = []
        self.goals = []

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self.paths.append([info["position"].copy()])
        self.goals.append(info["goal"].copy())
        return observation, info

    def step(self, action):
        result = self.env.step(action)
        info = result[-1]
        self.paths[-1].append(info["position"].copy())
        return result


def replay_paths(run: Path, steps: int, episodes: int) -> dict:
    """Replay a saved policy on its first held-out pairs and return the paths.

    The evaluator's own loop and action seed are used, so these are the episodes
    already scored in the run's evaluation file. A different outcome is an error.
    """
    run = Path(run)
    archive = f"policy_{steps}_steps.zip"
    evaluation_path = run / "evaluation-held_out.json"
    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    saved_row = next(
        row for row in evaluation["checkpoints"] if row["archive"] == archive
    )
    saved_episodes = saved_row["episodes"][:episodes]

    # The evaluator scores with one thread; match it so sampled actions agree.
    torch.set_num_threads(1)
    model = RecurrentPPO.load(run / archive, device="cpu")
    env = PathRecorder(make_agent_env(**model.navigation))
    try:
        room = env.unwrapped
        tasks = room.task_pairs(episodes)
        seed = evaluation["evaluation_seed"]
        scores = evaluate_episodes(model, env, tasks, seed=seed)
        if scores["episodes"] != saved_episodes:
            raise ValueError(f"{run / archive}: replay differs from {evaluation_path}.")

        bounds = tuple((size - 1) * room.step_size for size in room.grid_shape)
        return {
            "paths": [np.array(path) for path in env.paths],
            "goals": env.goals,
            "bounds": bounds,
            "goal_radius": room.goal_radius,
        }
    finally:
        env.close()


def _draw_path_2d(axis, path, goal, room, color):
    """Draw one episode in the square room, with the goal ring to scale."""
    width, height = room["bounds"]
    margin = 0.05 * width
    walls = Rectangle((0, 0), width, height, fill=False, edgecolor=INK, linewidth=0.8)
    axis.add_patch(walls)
    axis.plot(path[:, 0], path[:, 1], color=color, linewidth=1.4)
    axis.plot(path[0, 0], path[0, 1], marker="o", markersize=4.5, color=INK)
    ring = Circle(goal, room["goal_radius"], fill=False, edgecolor=INK, linewidth=1.2)
    axis.add_patch(ring)

    axis.set(
        xlim=(-margin, width + margin),
        ylim=(-margin, height + margin),
        aspect="equal",
        xticks=[],
        yticks=[],
    )
    for spine in axis.spines.values():
        spine.set_visible(False)


def _draw_path_3d(axis, path, goal, room, color):
    """Draw one episode in the cubic room, with its shadow on the floor."""
    floor = np.zeros(len(path))
    axis.plot(path[:, 0], path[:, 1], floor, color="0.75", linewidth=0.9)
    axis.plot(path[:, 0], path[:, 1], path[:, 2], color=color, linewidth=1.5)

    # A dotted line to the floor shows the height of the start and of the goal.
    for point, face in ((path[0], INK), (goal, "none")):
        x, y, z = point
        axis.plot([x, x], [y, y], [0, z], color="0.55", linewidth=0.8, linestyle=":")
        axis.plot(
            [x],
            [y],
            [z],
            marker="o",
            markersize=5.5,
            markerfacecolor=face,
            markeredgecolor=INK,
            markeredgewidth=1.2,
        )

    width, depth, height = room["bounds"]
    axis.set(
        xlim=(0, width),
        ylim=(0, depth),
        zlim=(0, height),
        xticks=[],
        yticks=[],
        zticks=[],
    )
    axis.set_box_aspect(room["bounds"])
    axis.view_init(elev=22, azim=-60)


def _path_key():
    """Explain the two markers once for the whole figure."""
    start = Line2D([], [], marker="o", color=INK, linestyle="none", label="Start")
    goal = Line2D(
        [],
        [],
        marker="o",
        markerfacecolor="none",
        markeredgecolor=INK,
        markeredgewidth=1.2,
        markersize=9,
        linestyle="none",
        label="Goal",
    )
    return [start, goal]


def draw_paths(
    root: Path, dimensions: int, output: Path, *, steps=None, episodes=PATH_EPISODES
):
    """Draw the three agents on the same held-out pairs, one episode per panel."""
    steps = PATH_STEPS[dimensions] if steps is None else steps
    is_3d = dimensions == 3
    panel_size = 2.4 if is_3d else 2.0
    figure_size = (panel_size * episodes, panel_size * len(AGENTS) + 0.4)
    figure = Figure(figsize=figure_size, layout="constrained")
    FigureCanvasAgg(figure)

    for row, agent in enumerate(AGENTS):
        run = Path(root) / f"rep-{REPETITION}" / f"{dimensions}d-{agent}"
        room = replay_paths(run, steps, episodes)
        for column in range(episodes):
            position = row * episodes + column + 1
            path, goal = room["paths"][column], room["goals"][column]
            color = AGENT_COLORS[agent]
            if is_3d:
                axis = figure.add_subplot(
                    len(AGENTS), episodes, position, projection="3d"
                )
                _draw_path_3d(axis, path, goal, room, color)
            else:
                axis = figure.add_subplot(len(AGENTS), episodes, position)
                _draw_path_2d(axis, path, goal, room, color)
            if column == 0:
                _label_row(axis, AGENT_LABELS[agent], is_3d)
            if is_3d and position == 1:
                # Naming the axes once is enough; every panel has the same view.
                axis.set_xlabel("x", labelpad=-14)
                axis.set_ylabel("y", labelpad=-14)
                axis.set_zlabel("z", labelpad=-14)

    figure.legend(
        handles=_path_key(), loc="outside lower center", ncols=2, frameon=False
    )
    _save(figure, output)


def _label_row(axis, label, is_3d):
    """Name the agent beside the first panel of its row."""
    if not is_3d:
        axis.set_ylabel(label)
        return
    axis.text2D(
        -0.08,
        0.5,
        label,
        transform=axis.transAxes,
        rotation=90,
        va="center",
        ha="center",
    )


def activity_maps(checkpoint: Path, batches: int, seed: int) -> dict:
    """Average hidden-unit and place-cell activity at each position of the room.

    Random walks are sampled as in pretraining and both quantities come from the
    same walks. Arrays are indexed by grid cell, then unit. A position that no
    walk reached keeps NaN.
    """
    model, cells, config = load_checkpoint(checkpoint)
    grid_shape = tuple(config.grid_shape)
    dimensions = len(grid_shape)
    visits = np.zeros(grid_shape, dtype=np.int64)
    hidden_total = np.zeros((*grid_shape, config.hidden_size))
    place_total = np.zeros((*grid_shape, config.n_cells))

    rng = np.random.default_rng(seed)
    for _ in range(batches):
        batch = config.batch(cells, rng, include_positions=True)
        cue = torch.from_numpy(batch["initial_code"])
        moves = torch.from_numpy(batch["displacements"])
        with torch.no_grad():
            hidden, place = model(cue, moves)

        # Flatten (walk, step) so each row is one visit to one grid cell.
        grid_cells = np.rint(batch["positions"] / config.step_size).astype(np.intp)
        index = tuple(grid_cells.reshape(-1, dimensions).T)
        np.add.at(visits, index, 1)
        np.add.at(hidden_total, index, hidden.numpy().reshape(-1, config.hidden_size))
        np.add.at(place_total, index, place.numpy().reshape(-1, config.n_cells))

    occupancy = np.where(visits > 0, visits, np.nan)[..., None]
    return {
        "hidden": hidden_total / occupancy,
        "place": place_total / occupancy,
        "visits": visits,
        "step_size": config.step_size,
    }


def _tile(maps, norm, cmap, gap=2):
    """Place every unit's (x, y) map in one image, row by row, y pointing up."""
    width, height, units = maps.shape
    columns = int(np.ceil(np.sqrt(units)))
    rows = int(np.ceil(units / columns))
    image_height = rows * (height + gap) - gap
    image_width = columns * (width + gap) - gap
    # Gaps stay white; NaN bins take the colormap's colour for missing values.
    image = np.ones((image_height, image_width, 4))
    for unit in range(units):
        row, column = divmod(unit, columns)
        top = row * (height + gap)
        left = column * (width + gap)
        upright = maps[:, :, unit].T[::-1]
        image[top : top + height, left : left + width] = cmap(norm(upright))
    return image


def _draw_block(figure, axis, maps, cmap_name, symmetric, title):
    """Show one quantity for all units on a single colour scale."""
    limit = float(np.nanmax(np.abs(maps)))
    norm = Normalize(-limit, limit) if symmetric else Normalize(0.0, limit)
    cmap = colormaps[cmap_name].with_extremes(bad=UNVISITED)
    axis.imshow(_tile(maps, norm, cmap), interpolation="nearest")
    axis.set_title(title)
    axis.set_axis_off()
    scale = ScalarMappable(norm=norm, cmap=cmap)
    figure.colorbar(
        scale, ax=axis, location="bottom", shrink=0.6, pad=0.03, label="Mean activity"
    )


def draw_activity(
    checkpoint: Path, output: Path, *, batches=ACTIVITY_BATCHES, seed=ACTIVITY_SEED
):
    """Draw all hidden units and all predicted place cells of one position network."""
    maps = activity_maps(checkpoint, batches, seed)
    hidden, place = maps["hidden"], maps["place"]
    is_3d = hidden.ndim == 4
    # The line naming the slice needs a little more room under the colour bars.
    figure = Figure(figsize=(11, 7.0 if is_3d else 6.7), layout="constrained")
    FigureCanvasAgg(figure)

    if is_3d:
        # A 3D room is shown as the horizontal slice at its middle height.
        middle = hidden.shape[2] // 2
        hidden, place = hidden[:, :, middle], place[:, :, middle]
        height = middle * maps["step_size"]
        figure.supxlabel(f"Horizontal slice at z = {height:.1f}", fontsize=9)

    left, right = figure.subplots(1, 2)
    _draw_block(figure, left, hidden, "RdBu_r", True, "Hidden units")
    _draw_block(figure, right, place, "viridis", False, "Predicted place cells")
    if np.isnan(hidden).any():
        key = Patch(facecolor=UNVISITED, label="Not visited")
        figure.legend(handles=[key], loc="outside lower right", frameon=False)
    _save(figure, output)


def _box(axis, center, size, text, edge=INK, face="white"):
    """Draw a rounded, labelled box centred on a point."""
    x, y = center
    width, height = size
    box = FancyBboxPatch(
        (x - width / 2, y - height / 2),
        width,
        height,
        boxstyle="round,pad=0.02,rounding_size=0.12",
        edgecolor=edge,
        facecolor=face,
        linewidth=1.4,
    )
    axis.add_patch(box)
    axis.text(x, y, text, ha="center", va="center", color=INK)


def _arrow(axis, start, end, color, connection="arc3"):
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=12,
        connectionstyle=connection,
        color=color,
        linewidth=1.6,
        shrinkA=0,
        shrinkB=0,
    )
    axis.add_patch(arrow)


def _frame(axis, left, width, title):
    """Outline a group of boxes; both groups share one height."""
    outline = Rectangle((left, 2.0), width, 3.6, fill=False, edgecolor=WIRE)
    axis.add_patch(outline)
    axis.text(left + width / 2, 5.3, title, ha="center", va="center", color=INK)


def draw_diagram(output: Path):
    """Draw what each of the three policies receives."""
    figure = Figure(figsize=(10.5, 4.4), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    axis.set(xlim=(0, 13.9), ylim=(0.5, 5.8))
    axis.set_axis_off()
    blue, orange, green = (AGENT_COLORS[agent] for agent in AGENTS)
    top, middle, bottom = 4.7, 3.6, 2.5
    # The network is read twice: once for the goal, then step by step for location.
    goal_row, location_row = 4.0, 2.75

    # The goal cue gives the stored goal; start cue and movement give location.
    inputs = {"Goal cue": 4.0, "Start cue": 3.15, "Movement": 2.3}
    targets = {
        "Goal cue": goal_row + 0.12,
        "Start cue": location_row + 0.17,
        "Movement": location_row - 0.12,
    }
    for text, y in inputs.items():
        _box(axis, (1.2, y), (1.8, 0.6), text)
        _arrow(axis, (2.1, y + 0.12), (3.75, targets[text]), WIRE)

    # The frozen position network. Each policy reads one column, both rows.
    _frame(axis, 3.5, 4.85, "Position network (frozen)")
    rows_middle = (goal_row + location_row) / 2
    _box(axis, (4.6, rows_middle), (1.94, 2.09), "", blue, "none")
    _box(axis, (7.0, rows_middle), (2.44, 2.09), "", orange, "none")
    for y in (goal_row, location_row):
        _box(axis, (4.6, y), (1.7, 0.6), "Hidden state")
        _box(axis, (7.0, y), (2.2, 0.6), "Predicted place cells")
        _arrow(axis, (5.45, y), (5.9, y), WIRE)

    # One policy per agent, outlined in the agent's colour.
    _frame(axis, 9.0, 3.0, "Policies")
    for agent, y in zip(AGENTS, (top, middle, bottom)):
        _box(axis, (10.5, y), (2.4, 0.6), AGENT_LABELS[agent], AGENT_COLORS[agent])
    elbow = "angle,angleA=90,angleB=180,rad=6"
    _arrow(axis, (4.6, rows_middle + 1.045), (9.3, top), blue, elbow)
    _arrow(axis, (8.22, middle), (9.3, middle), orange)

    # RL only reads the inputs directly, around the position network.
    for y in inputs.values():
        axis.plot([2.1, 2.8], [y - 0.12, y - 0.12], color=green, linewidth=1.6)
    route_x = [2.8, 2.8, 8.68, 8.68]
    route_y = [max(inputs.values()) - 0.12, 1.2, 1.2, bottom]
    axis.plot(route_x, route_y, color=green, linewidth=1.6)
    _arrow(axis, (8.68, bottom), (9.3, bottom), green)

    # Every policy also receives its previous action and returns the next one.
    _box(axis, (10.5, 1.0), (2.4, 0.6), "Previous action")
    _arrow(axis, (10.5, 1.3), (10.5, 2.0), WIRE)
    _arrow(axis, (12.0, middle), (12.7, middle), WIRE)
    axis.text(12.85, middle, "Action", ha="left", va="center", color=INK)
    _save(figure, output)


def _save(figure, output):
    """Write a new PNG; an existing figure is never replaced."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        figure.savefig(stream, format="png", dpi=160)
    print(output)


def build_figures(root: Path, output: Path) -> None:
    """Draw every figure from one study directory into a figure directory."""
    root, output = Path(root), Path(output)
    for dimensions in (2, 3):
        draw_paths(root, dimensions, output / f"paths-{dimensions}d.png")
        tracker = root / f"rep-{REPETITION}" / f"position-{dimensions}d.pt"
        draw_activity(tracker, output / f"activity-{dimensions}d.png")
    draw_diagram(output / "agents.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Study directory with saved runs.")
    parser.add_argument(
        "--output", type=Path, required=True, help="Directory for new figures."
    )
    args = parser.parse_args()
    build_figures(args.root, args.output)


if __name__ == "__main__":
    main()
