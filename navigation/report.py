"""Validate and plot matched navigation runs from their saved JSON results."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev

from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from navigation.observations import AGENTS
from navigation.train_policy import validate_save_steps

METRICS = ("success_rate", "mean_steps")
# Every figure uses the same colour and name for each agent.
AGENT_COLORS = {"internal": "#0072B2", "predicted": "#D55E00", "rl_only": "#009E73"}
AGENT_LABELS = {
    "internal": "Internal activity",
    "predicted": "Predicted place cells",
    "rl_only": "RL only",
}
# Print figures also give each agent a marker shape, so the curves can be told
# apart without colour.
AGENT_MARKERS = {"internal": "o", "predicted": "s", "rl_only": "^"}
ROOM_SETTINGS = (
    "goal_radius",
    "max_episode_steps",
    "goal_reward",
    "step_penalty",
    "holdout_seed",
    "holdout_count",
)


def _validate_repetitions(protocol):
    """Require all six conditions and separate policy RNG blocks per repetition."""
    runs = protocol["runs"]
    repetitions = sorted({run["repetition"] for run in runs})
    keys = [(run["dimensions"], run["agent"], run["repetition"]) for run in runs]
    expected = {
        (dimensions, agent, repetition)
        for repetition in repetitions
        for dimensions in (2, 3)
        for agent in AGENTS
    }
    if not runs or set(keys) != expected or len(keys) != len(expected):
        raise ValueError("Each repetition needs exactly one run of all six conditions.")
    seeds = []
    for repetition in repetitions:
        run_seeds = {run["seed"] for run in runs if run["repetition"] == repetition}
        if len(run_seeds) != 1:
            raise ValueError(
                "The six conditions must share a policy seed per repetition."
            )
        seeds.append(run_seeds.pop())
    seeds.sort()
    n_envs = protocol["config"]["n_envs"]
    if any(right - left < n_envs for left, right in zip(seeds, seeds[1:])):
        raise ValueError("Policy seed blocks overlap between repetitions.")
    return repetitions


def _tracker_map(protocol, repetitions):
    """Check the shared tracker/cue sources and matched room geometry."""
    records = protocol["trackers"]
    trackers = {(item["dimensions"], item["repetition"]): item for item in records}
    expected = {(dimensions, rep) for rep in repetitions for dimensions in (2, 3)}
    if set(trackers) != expected or len(trackers) != len(records):
        raise ValueError("Each repetition needs one tracker per dimension.")
    geometry = set()
    for dimensions in (2, 3):
        group = [trackers[dimensions, rep] for rep in repetitions]
        shapes = {tuple(item["config"]["grid_shape"]) for item in group}
        if len(shapes) != 1 or len(next(iter(shapes))) != dimensions:
            raise ValueError("Tracker grid shapes differ within a dimension.")
        paths = {Path(item["path"]).resolve() for item in group}
        if protocol["kind"] == "main" and len(paths) != len(group):
            raise ValueError("Main repetitions must use distinct tracker checkpoints.")
        geometry.update(
            (tuple(item["config"]["grid_shape"][:2]), item["config"]["step_size"])
            for item in group
        )
    if len(geometry) != 1:
        raise ValueError("Horizontal room bounds and movement distance must match.")
    for run in protocol["runs"]:
        tracker = trackers[run["dimensions"], run["repetition"]]
        if Path(run["checkpoint"]).resolve() != Path(tracker["path"]).resolve():
            raise ValueError(
                "All agents must share their repetition's tracker/cue source."
            )
    return trackers


def _validate_evaluation(evaluation, protocol, run, tracker):
    """Compare the native evaluation metadata with its declared protocol."""
    config, planned = protocol["config"], protocol["evaluation"]
    expected = {name: config[name] for name in ROOM_SETTINGS}
    expected.update(
        agent=run["agent"],
        grid_shape=tracker["config"]["grid_shape"],
        step_size=tracker["config"]["step_size"],
        training_seed=run["seed"],
        n_envs=config["n_envs"],
        n_steps=config["n_steps"],
        n_epochs=config["n_epochs"],
    )
    settings = evaluation["settings"]
    if any(settings.get(name) != value for name, value in expected.items()) or (
        settings.get("progress_reward", 0.0) != config.get("progress_reward", 0.0)
    ):
        raise ValueError(
            f"{run['directory']}: evaluation settings disagree with protocol."
        )
    if Path(settings["checkpoint"]).resolve() != Path(tracker["path"]).resolve():
        raise ValueError(f"{run['directory']}: evaluation uses a different tracker.")
    actual = (
        evaluation["split"],
        evaluation["task_count"],
        evaluation["evaluation_seed"],
        evaluation["deterministic"],
    )
    if actual != (planned["split"], planned["count"], planned["seed"], False):
        raise ValueError(f"{run['directory']}: evaluation split/count/seed differs.")
    if planned["split"] == "held_out" and not (
        0 < planned["count"] <= config["holdout_count"]
    ):
        raise ValueError("Held-out evaluation exceeds the reserved training split.")


def _validate_episode_counts(row, count, limit):
    """Verify aggregates include every episode and count failures at the limit."""
    episodes = row["episodes"]
    if count < 1 or len(episodes) != count:
        raise ValueError("Checkpoint episode count disagrees with the protocol.")
    for episode in episodes:
        success, steps = episode["success"], episode["steps"]
        if (
            not isinstance(success, bool)
            or type(steps) is not int
            or not 1 <= steps <= limit
        ):
            raise ValueError("Invalid episode success flag or step count.")
        if not success and steps != limit:
            raise ValueError("Unsuccessful episodes must count the full step limit.")
    expected = {
        "success_rate": mean(episode["success"] for episode in episodes),
        "mean_steps": mean(episode["steps"] for episode in episodes),
    }
    if any(not math.isclose(row[name], value) for name, value in expected.items()):
        raise ValueError("Checkpoint aggregates disagree with episode outcomes.")


def _select_checkpoints(evaluation, training, protocol):
    """Validate native save counters, retaining the final post-update snapshot."""
    config = protocol["config"]
    rollout = config["n_envs"] * config["n_steps"]
    last = training["steps"]
    if "save_steps" in protocol:
        saved_steps = validate_save_steps(
            protocol["save_steps"], protocol["total_steps"], rollout
        )
    else:
        interval = (
            math.ceil(protocol["save_every"] / config["n_envs"]) * config["n_envs"]
        )
        saved_steps = range(interval, last + 1, interval)
    expected = {
        f"policy_{step}_steps.zip": (
            step,
            ((step - 1) // rollout) * config["n_epochs"],
        )
        for step in saved_steps
    }
    expected["policy.zip"] = (last, last // rollout * config["n_epochs"])
    rows = evaluation["checkpoints"]
    actual = {row["archive"]: (row["num_timesteps"], row["_n_updates"]) for row in rows}
    if actual != expected or len(actual) != len(rows):
        raise ValueError("Missing, duplicated, or mismatched checkpoint counters.")
    selected = []
    for row in rows:
        _validate_episode_counts(
            row, protocol["evaluation"]["count"], config["max_episode_steps"]
        )
        if row["archive"] == "policy.zip" or row["num_timesteps"] < last:
            selected.append(
                {name: value for name, value in row.items() if name != "episodes"}
            )
    return sorted(selected, key=lambda row: row["num_timesteps"])


def read_training(root, protocol, run):
    """Read completion metadata and validate the declared training budget."""
    directory = root / run["directory"]
    training = json.loads((directory / "training.json").read_text(encoding="utf-8"))
    rollout = protocol["config"]["n_envs"] * protocol["config"]["n_steps"]
    if "save_steps" in protocol:
        validate_save_steps(protocol["save_steps"], protocol["total_steps"], rollout)
    steps = math.ceil(protocol["total_steps"] / rollout) * rollout
    expected = {
        "agent": run["agent"],
        "dimensions": run["dimensions"],
        "requested_steps": protocol["total_steps"],
        "steps": steps,
        "torch_threads": protocol["config"]["torch_threads"],
        "device": "cpu",
    }
    if any(training.get(name) != value for name, value in expected.items()):
        raise ValueError(
            f"{run['directory']}: training metrics disagree with protocol."
        )
    if not 0 < training["trainable_parameters"] <= training["policy_parameters"]:
        raise ValueError("Invalid policy parameter counts.")
    tracker_parameters = training["tracker_parameters"]
    if (run["agent"] == "rl_only" and tracker_parameters != 0) or (
        run["agent"] != "rl_only" and tracker_parameters <= 0
    ):
        raise ValueError("Tracker parameter count disagrees with the agent condition.")
    training["total_parameters"] = training["policy_parameters"] + tracker_parameters
    return training


def _load_run(root, protocol, run, tracker):
    """Read one run's metrics and validated aggregate evaluation rows."""
    training = read_training(root, protocol, run)
    directory = root / run["directory"]
    evaluation_path = directory / f"evaluation-{protocol['evaluation']['split']}.json"
    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    _validate_evaluation(evaluation, protocol, run, tracker)
    return {
        **run,
        "training": training,
        "evaluation_file": str(evaluation_path.relative_to(root)),
        "checkpoints": _select_checkpoints(evaluation, training, protocol),
    }


def _statistics(values, metrics=METRICS):
    """Summarize complete repetitions, leaving single-run dispersion undefined."""
    result = {}
    for metric in metrics:
        samples = [value[metric] for value in values]
        complete = all(sample is not None for sample in samples)
        result[metric] = {
            "mean": mean(samples) if complete else None,
            "sample_sd": stdev(samples) if complete and len(samples) > 1 else None,
        }
    return result


def _mean_curves(runs):
    curves = []
    for dimensions in (2, 3):
        for agent in AGENTS:
            group = [
                run
                for run in runs
                if run["dimensions"] == dimensions and run["agent"] == agent
            ]
            for index, row in enumerate(group[0]["checkpoints"]):
                values = [run["checkpoints"][index] for run in group]
                curves.append(
                    {
                        "dimensions": dimensions,
                        "agent": agent,
                        "num_timesteps": row["num_timesteps"],
                        "_n_updates": row["_n_updates"],
                        **_statistics(values),
                    }
                )
    return curves


def _paired_gaps(runs, repetitions):
    """Subtract paired agent results before summarizing across repetitions."""
    lookup = {(run["dimensions"], run["agent"], run["repetition"]): run for run in runs}
    gaps = []
    for dimensions in (2, 3):
        reference = lookup[dimensions, "internal", repetitions[0]]["checkpoints"]
        for index, row in enumerate(reference):
            values = []
            for repetition in repetitions:
                internal = lookup[dimensions, "internal", repetition]["checkpoints"][
                    index
                ]
                predicted = lookup[dimensions, "predicted", repetition]["checkpoints"][
                    index
                ]
                values.append(
                    {
                        "repetition": repetition,
                        **{
                            metric: internal[metric] - predicted[metric]
                            for metric in METRICS
                        },
                    }
                )
            gaps.append(
                {
                    "dimensions": dimensions,
                    "num_timesteps": row["num_timesteps"],
                    "_n_updates": row["_n_updates"],
                    "individual": values,
                    **_statistics(values),
                }
            )
    return gaps


def _threshold_crossings(runs, repetitions, threshold):
    """Keep observed crossings and noncrossers without imputing a learning time."""
    crossings = []
    for run in runs:
        first = next(
            (row for row in run["checkpoints"] if row["success_rate"] >= threshold),
            None,
        )
        crossings.append(
            {
                "dimensions": run["dimensions"],
                "agent": run["agent"],
                "repetition": run["repetition"],
                "first_saved_steps": first["num_timesteps"] if first else None,
                "right_censored": first is None,
                "observed_through": run["checkpoints"][-1]["num_timesteps"],
            }
        )
    lookup = {
        (row["dimensions"], row["agent"], row["repetition"]): row for row in crossings
    }
    groups = []
    gaps = []
    for dimensions in (2, 3):
        for agent in AGENTS:
            values = [
                lookup[dimensions, agent, repetition] for repetition in repetitions
            ]
            groups.append(
                {
                    "dimensions": dimensions,
                    "agent": agent,
                    **_statistics(values, ("first_saved_steps",)),
                }
            )
        for repetition in repetitions:
            internal = lookup[dimensions, "internal", repetition]["first_saved_steps"]
            predicted = lookup[dimensions, "predicted", repetition]["first_saved_steps"]
            gaps.append(
                {
                    "dimensions": dimensions,
                    "repetition": repetition,
                    "internal_minus_predicted": (
                        internal - predicted
                        if internal is not None and predicted is not None
                        else None
                    ),
                }
            )
    return {
        "threshold": threshold,
        "runs": crossings,
        "groups": groups,
        "paired_gaps": gaps,
    }


def _plot_dimension(summary, dimensions, path, *, paper=False):
    """Draw all runs and their means; PDFs and paper PNGs use the print style.

    Standalone reports include sample-SD error bars and explanatory text.
    Paper figures show spread through the run lines and leave prose to captions.
    """
    is_pdf = path.suffix.lower() == ".pdf"
    paper = paper or is_pdf
    style = {
        "font.family": "STIXGeneral",
        "font.size": 10,
        "mathtext.fontset": "cm",
        "axes.linewidth": 0.6,
        "pdf.fonttype": 42,
    }
    # The print axes end exactly at the bounds of both measures, so a curve
    # that reaches a bound lies on the frame. It is drawn over the frame and
    # is not clipped at the axes edge.
    over_frame = {"clip_on": False, "zorder": 3} if paper else {}
    with rc_context(style if paper else {}):
        size = (5.5, 2.55) if paper else (10, 4.5)
        figure = Figure(figsize=size, layout="constrained")
        FigureCanvasAgg(figure)
        axes = figure.subplots(1, 2)
        for axis, metric, ylabel in zip(
            axes, METRICS, ("Success rate", "Mean steps per episode")
        ):
            for agent in AGENTS:
                individual = [
                    run
                    for run in summary["runs"]
                    if run["dimensions"] == dimensions and run["agent"] == agent
                ]
                for run in individual:
                    rows = run["checkpoints"]
                    axis.plot(
                        [row["num_timesteps"] for row in rows],
                        [row[metric] for row in rows],
                        color=AGENT_COLORS[agent],
                        linewidth=0.6 if paper else 0.8,
                        alpha=0.45 if paper else 0.3,
                        marker="" if paper else ".",
                        **over_frame,
                    )
                rows = [
                    row
                    for row in summary["curves"]
                    if row["dimensions"] == dimensions and row["agent"] == agent
                ]
                steps = [row["num_timesteps"] for row in rows]
                averages = [row[metric]["mean"] for row in rows]
                # Print figures and single repetitions get no error bars;
                # errorbar then draws only the mean line.
                deviations = (
                    [row[metric]["sample_sd"] for row in rows]
                    if len(individual) > 1 and not paper
                    else None
                )
                axis.errorbar(
                    steps,
                    averages,
                    yerr=deviations,
                    color=AGENT_COLORS[agent],
                    label=AGENT_LABELS[agent],
                    linewidth=1.6 if paper else 2,
                    marker=AGENT_MARKERS[agent] if paper else "o",
                    markersize=3.5 if paper else 3,
                    markevery=max(1, len(steps) // 8) if paper else 1,
                    capsize=3,
                    **over_frame,
                )
            axis.set(
                xlabel="Training steps",
                ylabel=ylabel,
                xscale="log" if summary["kind"] == "main" else "linear",
            )
            axis.grid(alpha=0.2)
        if paper:
            # Success is stored as a fraction and labelled in percent.
            axes[0].set_ylabel("Success rate (%)")
            axes[0].yaxis.set_major_formatter(
                PercentFormatter(xmax=1, decimals=0, symbol=None)
            )
            # A dashed line behind the curves marks the 90% success level.
            axes[0].axhline(0.9, color="0.4", linewidth=0.5, linestyle="--", zorder=1)
            # Both rooms share the same exact range in each panel.
            axes[0].set_ylim(0, 1)
            axes[1].set_ylim(0, 100)
            handles, labels = axes[0].get_legend_handles_labels()
            figure.legend(
                handles,
                labels,
                loc="outside lower center",
                ncols=3,
                fontsize=9.5,
                frameon=False,
            )
        else:
            figure.suptitle(f"{dimensions}D")
            lower, upper = axes[0].get_ylim()
            axes[0].set_ylim(min(0, lower), max(1, upper))
            axes[1].set_ylim(bottom=min(0, axes[1].get_ylim()[0]))
            axes[0].legend(fontsize=8)
            figure.supxlabel(
                "Thin lines: individual repetitions; thick lines: mean; "
                "error bars: sample SD"
                if len(summary["repetitions"]) > 1
                else "One repetition; sample SD unavailable.",
                fontsize=8,
            )
        with path.open("xb") as stream:
            figure.savefig(
                stream, format="pdf" if is_pdf else "png", dpi=300 if paper else 160
            )


def build_report(root: Path, output: Path) -> dict:
    """Write one summary and two figures only after every run passes validation."""
    root, output = Path(root), Path(output)
    names = ("summary.json", "learning-curves-2d.png", "learning-curves-3d.png")
    if any((output / name).exists() for name in names):
        raise FileExistsError(f"{output} already contains report outputs.")
    protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    if protocol["kind"] not in ("pilot", "main"):
        raise ValueError("Protocol kind must be 'pilot' or 'main'.")
    if protocol["evaluation"]["split"] not in ("development", "held_out"):
        raise ValueError("Unknown evaluation split.")
    repetitions = _validate_repetitions(protocol)
    trackers = _tracker_map(protocol, repetitions)
    runs = [
        _load_run(root, protocol, run, trackers[run["dimensions"], run["repetition"]])
        for run in protocol["runs"]
    ]
    runs.sort(key=lambda run: (run["dimensions"], run["agent"], run["repetition"]))
    split = protocol["evaluation"]["split"]
    summary = {
        "kind": protocol["kind"],
        "split": split,
        "scope": (
            f"{protocol['kind'].capitalize()} results on "
            f"{split.replace('_', ' ')} tasks."
        ),
        "repetitions": repetitions,
        "protocol_file": str(root.resolve() / "protocol.json"),
        "evaluation": protocol["evaluation"],
        "pretraining": protocol["trackers"],
        "runs": runs,
        "curves": _mean_curves(runs),
        "paired_gaps": _paired_gaps(runs, repetitions),
    }
    if "success_threshold" in protocol.get("analysis", {}):
        summary["saved_threshold_crossings"] = _threshold_crossings(
            runs, repetitions, protocol["analysis"]["success_threshold"]
        )
    serialized = json.dumps(summary, indent=2, allow_nan=False)
    output.mkdir(parents=True, exist_ok=True)
    for dimensions in (2, 3):
        _plot_dimension(
            summary, dimensions, output / f"learning-curves-{dimensions}d.png"
        )
    with (output / "summary.json").open("x", encoding="utf-8") as stream:
        stream.write(serialized + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, help="Experiment directory with protocol.json."
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New report directory."
    )
    args = parser.parse_args()
    build_report(args.root, args.output)
    print(args.output / "summary.json")


if __name__ == "__main__":
    main()
