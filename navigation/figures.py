"""Draw policy paths, activity maps, the agent diagram and the task figure."""

import argparse
import itertools
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from matplotlib import colormaps, rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Ellipse, Patch, Polygon, Rectangle
from sb3_contrib import RecurrentPPO

from navigation.envs.movement import grid_positions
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
UNVISITED = "0.8"
# Every 3D room is seen from this direction, in degrees.
VIEW_ELEVATION = 22
VIEW_AZIMUTH = -60

# The agent diagram and the task figure are drawn at the report's text width, so
# their type and lines print at the sizes given here. Positions and lengths are
# in inches; type sizes and line widths are in points.
DIAGRAM_SIZE = (5.5, 2.19)
DIAGRAM_STYLE = {
    # Both fonts ship with Matplotlib, so every machine draws the same figure.
    # They are close to the report's: Times for words, Computer Modern for symbols.
    "font.family": "STIXGeneral",
    "mathtext.fontset": "cm",
    "font.size": 8,
}
# Resolution of the PNG copy, which makes it about as wide as the other figures.
DIAGRAM_DPI = 300
LINE = "black"
STROKE = 0.6
DASHES = (0, (4, 2.5))
ARROW_HEAD_LENGTH = 0.06
ARROW_HEAD_HALF_WIDTH = 0.021
CELL_HEIGHT = 0.24
# Text sits on a baseline this far below the middle of its cell.
BASELINE_DROP = 0.036
POLICY_LABELS = {
    "internal": "Internal-activity policy",
    "predicted": "Predicted-place-cell policy",
    "rl_only": "RL-only policy",
}

# The task figure shows the rooms of the study: 25 positions on each axis, 1/6
# apart, and a goal region of radius 0.25.
TASK_SIZE = (5.5, 2.1)
TASK_POSITIONS = 25
TASK_SPACING = 1 / 6
TASK_GOAL_RADIUS = 0.25
# One start and one goal for each room, as grid cells chosen to be easy to see.
TASK_EXAMPLES = {
    2: {"start": (19, 17), "goal": (6, 8)},
    3: {"start": (2, 5, 7), "goal": (13, 11, 12)},
}
# Inches on the page for one unit of room length, the same in both rooms.
TASK_SCALE = 0.30
# For each axis of a room: the corner its ticks start from, as a fraction of the
# room's side, and the direction on the page in which they point.
TASK_TICKS = {
    2: (((0, 0), (0, -1)), ((0, 0), (-1, 0))),
    3: (((0, 0, 0), (0, -1)), ((1, 0, 0), (0.6, -0.8)), ((1, 1, 0), (1, 0))),
}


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
    axis.view_init(elev=VIEW_ELEVATION, azim=VIEW_AZIMUTH)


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


def _line(axis, xs, ys, color=LINE, dashed=False, width=STROKE):
    """Add a thin straight line. Unlike ``axis.plot`` it leaves the limits alone."""
    line = Line2D(
        xs,
        ys,
        color=color,
        linewidth=width,
        linestyle=DASHES if dashed else "solid",
        solid_capstyle="butt",
        dash_capstyle="butt",
    )
    axis.add_line(line)


def _arrow(axis, start, end, color=LINE, dashed=False):
    """Draw a straight arrow with a small filled head at ``end``."""
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    along = (end - start) / np.linalg.norm(end - start)
    across = np.array([-along[1], along[0]])

    # The shaft stops where the head begins, so the tip stays sharp.
    head_base = end - ARROW_HEAD_LENGTH * along
    _line(axis, [start[0], head_base[0]], [start[1], head_base[1]], color, dashed)
    corners = [
        end,
        head_base + ARROW_HEAD_HALF_WIDTH * across,
        head_base - ARROW_HEAD_HALF_WIDTH * across,
    ]
    axis.add_patch(Polygon(corners, facecolor=color, edgecolor="none"))


def _canvas(size):
    """Start a figure whose one axis covers it and is measured in inches."""
    figure = Figure(figsize=size)
    FigureCanvasAgg(figure)
    axis = figure.add_axes((0, 0, 1, 1))
    axis.set(xlim=(0, size[0]), ylim=(0, size[1]))
    axis.set_axis_off()
    return figure, axis


def _label(axis, x, y, text, align="center", size=None, backed=False):
    """Write text in a row at height ``y``; labels in one row share a baseline.

    ``backed`` puts white behind the text where it lies over other marks.
    """
    baseline = y - BASELINE_DROP
    backing = None
    if backed:
        backing = {"facecolor": "white", "edgecolor": "none", "pad": 1.0}
    axis.text(
        x,
        baseline,
        text,
        ha=align,
        va="baseline",
        color=LINE,
        fontsize=size,
        bbox=backing,
    )


def _stack(axis, left, top, width, cells, align="center"):
    """Draw one box of stacked cells and return the height of its lower edge.

    ``cells`` lists (text, rows) from the top down. A cell of two rows is twice
    as tall, so it lines up with two cells of the box beside it.
    """
    rows = sum(count for _, count in cells)
    bottom = top - rows * CELL_HEIGHT
    outline = Rectangle(
        (left, bottom),
        width,
        top - bottom,
        facecolor="white",
        edgecolor=LINE,
        linewidth=STROKE,
    )
    axis.add_patch(outline)

    cell_top = top
    for index, (text, count) in enumerate(cells):
        cell_height = count * CELL_HEIGHT
        if index > 0:
            # A hairline separates the cells of one box.
            _line(axis, [left, left + width], [cell_top, cell_top], "0.5", width=0.4)
        text_x = left + 0.07 if align == "left" else left + width / 2
        _label(axis, text_x, cell_top - cell_height / 2, text, align)
        cell_top -= cell_height
    return bottom


def _policy(axis, center, top, width, text, color):
    """Draw one agent's policy with its previous action and its next action."""
    height = 0.26
    bottom = top - height
    box = Rectangle(
        (center - width / 2, bottom),
        width,
        height,
        facecolor="white",
        edgecolor=color,
        linewidth=0.9,
    )
    axis.add_patch(box)
    _label(axis, center, top - height / 2, text)

    # The previous action enters from below and the next action leaves beside it.
    arrow_length = 0.17
    previous_x = center - 0.2
    next_x = center + 0.2
    _arrow(axis, (previous_x, bottom - arrow_length), (previous_x, bottom))
    _arrow(axis, (next_x, bottom), (next_x, bottom - arrow_length))
    label_y = bottom - arrow_length - 0.09
    # The braces keep the minus sign close, as LaTeX sets it in a subscript.
    _label(axis, previous_x, label_y, "$a_{t{-}1}$")
    _label(axis, next_x, label_y, "$a_t$")


def _key(axis, left, top):
    """Say once what the two kinds of arrow mean."""
    entries = (("at the start of an episode", True), ("at every step", False))
    for index, (text, dashed) in enumerate(entries):
        y = top - 0.17 * index
        _arrow(axis, (left, y), (left + 0.34, y), dashed=dashed)
        _label(axis, left + 0.42, y, text, "left", size=7.5)


def draw_diagram(output: Path):
    """Draw where each of the three policies gets its inputs.

    ``output`` ends in .pdf for the report or in .png for the README. Both files
    come from this one drawing.
    """
    with rc_context(DIAGRAM_STYLE):
        figure, axis = _canvas(DIAGRAM_SIZE)

        # Three rows of signals: the goal, the start cue and the displacement.
        # The current location takes the lower two rows.
        goal_row, start_row, move_row = 1.62, 1.38, 1.14
        location_row = (start_row + move_row) / 2
        top = goal_row + CELL_HEIGHT / 2

        # Left and right edges of the three boxes, in the order the signals flow.
        cues_left, cues_right = 0.10, 1.66
        hidden_left, hidden_right = 2.34, 3.04
        predicted_left, predicted_right = 4.22, 4.92
        cues_x = (cues_left + cues_right) / 2
        hidden_x = (hidden_left + hidden_right) / 2
        predicted_x = (predicted_left + predicted_right) / 2

        # The position network is shaded. The cues and the policies are outside.
        network = Rectangle(
            (1.92, 0.90), 3.48, 1.26, facecolor="0.95", edgecolor="0.6", linewidth=0.5
        )
        axis.add_patch(network)
        _label(axis, 2.00, 2.04, "Position network (weights fixed)", "left")
        _label(axis, hidden_x, 1.85, "Hidden state")
        _label(axis, predicted_x, 1.85, "Predicted place cells")

        cues = (
            (r"Goal cue $p(x_{\mathrm{goal}})$", 1),
            (r"Start cue $p(x_0)$, then zeros", 1),
            (r"Measured displacement $\Delta x_t$", 1),
        )
        hidden = ((r"$h_{\mathrm{goal}}$", 1), (r"$h_t$", 2))
        predicted = ((r"$\hat{p}_{\mathrm{goal}}$", 1), (r"$\hat{p}_t$", 2))
        bottom = _stack(axis, cues_left, top, cues_right - cues_left, cues, "left")
        _stack(axis, hidden_left, top, hidden_right - hidden_left, hidden)
        _stack(axis, predicted_left, top, predicted_right - predicted_left, predicted)

        # A cue sets a hidden state once; the displacement updates it every step.
        _arrow(axis, (cues_right, goal_row), (hidden_left, goal_row), dashed=True)
        _arrow(axis, (cues_right, start_row), (hidden_left, start_row), dashed=True)
        _arrow(axis, (cues_right, move_row), (hidden_left, move_row))

        # One readout serves both rows: the goal once, the location every step.
        _arrow(axis, (hidden_right, goal_row), (predicted_left, goal_row), dashed=True)
        _arrow(axis, (hidden_right, location_row), (predicted_left, location_row))
        readout_x = (hidden_right + predicted_left) / 2
        _label(axis, readout_x, (goal_row + location_row) / 2, "softmax readout")

        # Each agent has its own policy, drawn under the box of signals it reads.
        policy_top = 0.65
        columns = (
            ("rl_only", cues_x, 0.95),
            ("internal", hidden_x, 1.36),
            ("predicted", predicted_x, 1.52),
        )
        for agent, center, box_width in columns:
            color = AGENT_COLORS[agent]
            _arrow(axis, (center, bottom), (center, policy_top), color)
            _policy(axis, center, policy_top, box_width, POLICY_LABELS[agent], color)

        _key(axis, cues_left, 2.04)
        _save(figure, output, dpi=DIAGRAM_DPI)


def _dots(axis, points, size, color=LINE):
    """Mark each point with a filled circle ``size`` points across."""
    points = np.atleast_2d(points)
    marks = Line2D(
        points[:, 0],
        points[:, 1],
        linestyle="none",
        marker="o",
        markersize=size,
        markerfacecolor=color,
        markeredgewidth=0,
    )
    axis.add_line(marks)


def _room_view(dimensions):
    """Return the (dimensions, 2) matrix that lays room coordinates on the page.

    A 2D room is drawn as it is. A 3D room is seen from the direction of the
    path figures, without perspective, so a length looks the same wherever it is.
    """
    if dimensions == 2:
        return np.eye(2)
    elevation, azimuth = np.radians([VIEW_ELEVATION, VIEW_AZIMUTH])
    across = [-np.sin(azimuth), np.cos(azimuth), 0.0]
    upward = [
        -np.sin(elevation) * np.cos(azimuth),
        -np.sin(elevation) * np.sin(azimuth),
        np.cos(elevation),
    ]
    return np.column_stack([across, upward])


def _room_placer(dimensions, origin):
    """Return a function that turns room coordinates into places on the page."""
    view = TASK_SCALE * _room_view(dimensions)
    origin = np.asarray(origin, dtype=float)

    def place(points):
        return origin + np.asarray(points, dtype=float) @ view

    return place


def _draw_walls(axis, place, dimensions):
    """Outline the room. The three edges behind a 3D room are drawn lighter."""
    side = (TASK_POSITIONS - 1) * TASK_SPACING
    corners = side * np.array(list(itertools.product((0, 1), repeat=dimensions)))
    far_corner = None
    if dimensions == 3:
        toward_viewer = np.cross(*_room_view(3).T)
        far_corner = corners[np.argmin(corners @ toward_viewer)]

    for first, second in itertools.combinations(corners, 2):
        is_edge = np.count_nonzero(first != second) == 1
        if not is_edge:
            continue
        is_behind = far_corner is not None and (
            np.array_equal(first, far_corner) or np.array_equal(second, far_corner)
        )
        color = "0.6" if is_behind else LINE
        _line(axis, *zip(place(first), place(second)), color)


def _draw_ticks(axis, place, dimensions):
    """Mark every position along each axis and number the whole coordinates."""
    side = (TASK_POSITIONS - 1) * TASK_SPACING
    cells_per_unit = round(1 / TASK_SPACING)
    for axis_index, (corner, outward) in enumerate(TASK_TICKS[dimensions]):
        outward = np.array(outward, dtype=float)
        starts_at_origin = not any(corner)
        for cell in range(TASK_POSITIONS):
            position = side * np.array(corner, dtype=float)
            position[axis_index] = cell * TASK_SPACING
            foot = place(position)
            is_whole = cell % cells_per_unit == 0
            tip = foot + (0.045 if is_whole else 0.022) * outward
            _line(axis, *zip(foot, tip), width=0.4)
            # Where two axes meet away from the origin, one 0 would crowd the
            # other axis's last number, so it is left out.
            if is_whole and (cell > 0 or starts_at_origin):
                number = foot + 0.125 * outward
                text = str(cell // cells_per_unit)
                _label(axis, number[0], number[1], text, size=7)


def _draw_room(axis, dimensions, origin):
    """Draw one room to scale with its example start and goal.

    Return where the start is on the page, for the enlarged view to point at.
    """
    place = _room_placer(dimensions, origin)
    example = TASK_EXAMPLES[dimensions]
    start = TASK_SPACING * np.array(example["start"])
    goal = TASK_SPACING * np.array(example["goal"])
    start_on_page = place(start)
    goal_on_page = place(goal)

    # The goal region is a disk in 2D and a sphere in 3D. Both look round here.
    radius = TASK_SCALE * TASK_GOAL_RADIUS
    region = Circle(
        goal_on_page, radius, facecolor="0.87", edgecolor=LINE, linewidth=STROKE
    )
    axis.add_patch(region)
    if dimensions == 3:
        # A level circle, flattened by the view, sets the sphere apart from a disk.
        flattening = np.sin(np.radians(VIEW_ELEVATION))
        level_circle = Ellipse(
            goal_on_page,
            2 * radius,
            2 * radius * flattening,
            fill=False,
            edgecolor="0.45",
            linewidth=0.4,
        )
        axis.add_patch(level_circle)

    # Dots mark the positions of a 2D room, or those on the floor of a 3D room.
    lattice = np.zeros((TASK_POSITIONS**2, dimensions))
    lattice[:, :2] = grid_positions((TASK_POSITIONS,) * 2, TASK_SPACING)
    _dots(axis, place(lattice), 0.9, "0.62")
    # Reaching any position inside the region counts, so those are drawn darker.
    distance = np.linalg.norm(lattice - goal, axis=1)
    _dots(axis, place(lattice[distance <= TASK_GOAL_RADIUS]), 1.3)

    # The walls pass through the outermost positions and are drawn over their dots.
    _draw_walls(axis, place, dimensions)
    _draw_ticks(axis, place, dimensions)

    if dimensions == 3:
        # A dashed line to the floor shows how high the start and the goal are.
        for point in (start, goal):
            floor_point = np.array([point[0], point[1], 0.0])
            _line(axis, *zip(place(point), place(floor_point)), "0.4", dashed=True)
            _dots(axis, place(floor_point), 1.3)

    _dots(axis, start_on_page, 3.2)
    _dots(axis, goal_on_page, 1.3)
    goal_label_y = goal_on_page[1] + radius + 0.09
    _label(axis, goal_on_page[0], goal_label_y, "Goal", backed=True)
    return start_on_page


def _draw_moves(axis, dimensions, center, start_on_page):
    """Enlarge the start and draw the moves the agent can make from a position.

    The start is also named here, on the side away from the enlarged view.
    """
    center = np.asarray(center, dtype=float)
    radius = 0.36
    lens = Circle(center, radius, facecolor="white", edgecolor="0.6", linewidth=0.5)
    axis.add_patch(lens)

    # A thin line ties the enlarged view to the position it shows.
    toward_lens = center - start_on_page
    toward_lens /= np.linalg.norm(toward_lens)
    near_start = start_on_page + 0.04 * toward_lens
    lens_edge = center - radius * toward_lens
    _line(axis, *zip(near_start, lens_edge), "0.6", width=0.5)
    lens_is_right = center[0] > start_on_page[0]
    label_x = start_on_page[0] + (-0.07 if lens_is_right else 0.07)
    label_align = "right" if lens_is_right else "left"
    _label(axis, label_x, start_on_page[1], "Start", label_align, backed=True)

    # One row for each axis: where a move of one grid spacing leads on the page.
    steps = 0.23 * _room_view(dimensions)
    moves = []
    for step in steps:
        moves += [step, -step]
    neighbors = list(moves)
    if dimensions == 2:
        # The diagonal neighbors are positions too, but no single move reaches them.
        for x_move in moves[:2]:
            for y_move in moves[2:]:
                neighbors.append(x_move + y_move)
    _dots(axis, center + np.array(neighbors), 2.2, "0.62")

    for move in moves:
        # Each arrow stops short of the dots at its two ends.
        length = np.linalg.norm(move)
        tail = center + move * (0.03 / length)
        tip = center + move * (1 - 0.035 / length)
        _arrow(axis, tail, tip)
    _dots(axis, center, 3.2)
    # The length of a move is written beside the arrow that points up the page.
    spacing_label = center + steps[-1] / 2 + (-0.11, 0)
    _label(axis, spacing_label[0], spacing_label[1], "1/6", size=7)


def draw_task(output: Path):
    """Draw the 2D and 3D rooms, each with an example start, goal and the moves.

    ``output`` ends in .pdf for the report or in .png for a preview. Both files
    come from this one drawing.
    """
    with rc_context(DIAGRAM_STYLE):
        figure, axis = _canvas(TASK_SIZE)
        # For each room: where its origin and its enlarged view sit on the page.
        layout = {2: ((0.55, 0.40), (2.50, 1.55)), 3: ((3.35, 0.44), (2.50, 0.55))}
        for dimensions, (origin, lens_center) in layout.items():
            start_on_page = _draw_room(axis, dimensions, origin)
            _draw_moves(axis, dimensions, lens_center, start_on_page)
        _save(figure, output, dpi=DIAGRAM_DPI)


def _save(figure, output, dpi=160):
    """Write a new PNG or PDF, as the suffix says. A file is never replaced."""
    output = Path(output)
    file_format = output.suffix.lstrip(".").lower()
    if file_format not in ("png", "pdf"):
        raise ValueError(f"{output}: figures are written as .png or .pdf files.")
    # Without a creation time the same drawing always gives the same PDF.
    metadata = {"CreationDate": None} if file_format == "pdf" else None

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        figure.savefig(stream, format=file_format, dpi=dpi, metadata=metadata)
    print(output)


def build_figures(root: Path, output: Path) -> None:
    """Draw every figure from one study directory into a figure directory."""
    root, output = Path(root), Path(output)
    for dimensions in (2, 3):
        draw_paths(root, dimensions, output / f"paths-{dimensions}d.png")
        tracker = root / f"rep-{REPETITION}" / f"position-{dimensions}d.pt"
        draw_activity(tracker, output / f"activity-{dimensions}d.png")
    # The report includes the PDFs. The PNG copies are for the README and previews.
    for name, draw in (("agents", draw_diagram), ("task", draw_task)):
        for suffix in ("pdf", "png"):
            draw(output / f"{name}.{suffix}")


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
