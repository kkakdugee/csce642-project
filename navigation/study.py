"""Run the recorded main study in separate training and held-out scoring stages."""

import argparse
import json
import os
import platform
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from importlib.metadata import version
from itertools import repeat
from pathlib import Path
from time import perf_counter

import torch

from navigation.envs.room import RoomEnv
from navigation.evaluate_policy import evaluate_run
from navigation.experiment import check_previous_tasks, tracker_record
from navigation.observations import AGENTS
from navigation.pretrain import PretrainingConfig, load_checkpoint, pretrain
from navigation.report import (
    _load_run,
    _tracker_map,
    _validate_repetitions,
    read_training,
)
from navigation.train_policy import NavigationConfig, train, validate_save_steps


def software_versions():
    return {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        **{
            name: version(name)
            for name in (
                "numpy",
                "gymnasium",
                "matplotlib",
                "sb3-contrib",
                "stable-baselines3",
            )
        },
    }


def _write_protocol(path, protocol):
    """Keep the previous complete protocol if a write is interrupted."""
    serialized = json.dumps(protocol, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(
        mode="w", dir=path.parent, encoding="utf-8", delete=False
    ) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_text(serialized, encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _plan_repetition(root, assignment, templates):
    repetition, host = assignment["repetition"], assignment["host"]
    if type(repetition) is not int or repetition < 1 or not host:
        raise ValueError("Repetitions need a positive integer ID and a host.")
    trackers, runs = [], []
    for dimensions in (2, 3):
        config = dict(templates[dimensions]["config"])
        seed = assignment["tracker_seeds"][dimensions]
        if type(seed) is not int or seed == config["seed"] or not 0 <= seed < 2**32:
            raise ValueError("Main trackers need fresh 32-bit seeds.")
        config["seed"] = seed
        checkpoint = str(root / f"rep-{repetition}/position-{dimensions}d.pt")
        trackers.append(
            {
                "dimensions": dimensions,
                "repetition": repetition,
                "host": host,
                "path": checkpoint,
                "config": config,
                "metrics": None,
            }
        )
        runs.extend(
            {
                "dimensions": dimensions,
                "agent": agent,
                "repetition": repetition,
                "host": host,
                "seed": assignment["policy_seed"],
                "checkpoint": checkpoint,
                "directory": f"rep-{repetition}/{dimensions}d-{agent}",
            }
            for agent in AGENTS
        )
    return trackers, runs


def prepare_study(
    output, recipe_path, assignments, *, save_steps, code_commit, workers=3
):
    """Freeze the recipe, fresh seeds, hosts and endpoints before any training."""
    output, recipe_path = Path(output).resolve(), Path(recipe_path).resolve()
    if output.exists():
        raise FileExistsError(f"{output} already exists; choose a new study directory.")
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    config = NavigationConfig(**recipe["config"])
    if min(config.holdout_count, config.n_envs, config.n_steps, workers) < 1:
        raise ValueError(
            "Holdout count, rollout sizes and worker count must be positive."
        )
    save_steps = validate_save_steps(
        save_steps, recipe["total_steps"], config.n_envs * config.n_steps
    )
    templates = {row["dimensions"]: row for row in recipe["trackers"]}
    trackers, runs = [], []
    for assignment in assignments:
        planned_trackers, planned_runs = _plan_repetition(output, assignment, templates)
        trackers.extend(planned_trackers)
        runs.extend(planned_runs)
    protocol = {
        "kind": "main",
        "recipe_protocol": str(recipe_path),
        "code_commit": code_commit,
        "total_steps": recipe["total_steps"],
        "save_steps": list(save_steps),
        "config": asdict(config),
        "evaluation": {
            "split": "held_out",
            "count": config.holdout_count,
            "seed": recipe["evaluation"]["seed"],
        },
        "workers": workers,
        "trackers": trackers,
        "runs": runs,
        "prior_evaluations": recipe["prior_evaluations"],
        "prior_overlap": 0,
        "software": software_versions(),
        "analysis": {
            "success_threshold": 0.9,
            "learning_speed": "First selected saved archive reaching the threshold.",
            "noncrossers": "Right-censored beyond the budget; crossing is null.",
            "comparison": (
                "Raw internal-minus-predicted gaps, paired within each dimension; "
                "show 2D and 3D side by side, without a ratio or cross-dimension test."
            ),
            "crossing_summary": (
                "Mean and sample SD only when every planned repetition crosses; "
                "otherwise both remain null and all per-run results stay visible."
            ),
            "final_policy": "policy.zip, after the last rollout optimization.",
        },
        "stop": (
            "Complete the planned repetitions without tuning or seed replacement. "
            "Score reserved pairs only after every planned policy finishes training. "
            "Keep finite weak results; stop and report a non-finite tracker or fault."
        ),
    }
    _validate_plan(protocol)
    if any(
        abs(run["seed"] - previous["seed"]) < config.n_envs
        for run in runs
        for previous in recipe["runs"]
    ):
        raise ValueError("Main policy seeds must not overlap the pilot's seed blocks.")
    for template in templates.values():
        room = RoomEnv(
            grid_shape=template["config"]["grid_shape"],
            step_size=template["config"]["step_size"],
            goal_radius=config.goal_radius,
            holdout_seed=config.holdout_seed,
            holdout_count=config.holdout_count,
        )
        check_previous_tasks(room, protocol["prior_evaluations"])
    output.mkdir(parents=True)
    path = output / "protocol.json"
    _write_protocol(path, protocol)
    return path


def _validate_plan(protocol):
    if protocol["kind"] != "main" or protocol["evaluation"]["split"] != "held_out":
        raise ValueError("This launcher requires a held-out main-study protocol.")
    repetitions = _validate_repetitions(protocol)
    trackers = _tracker_map(protocol, repetitions)
    for dimensions in (2, 3):
        seeds = [trackers[dimensions, rep]["config"]["seed"] for rep in repetitions]
        if len(set(seeds)) != len(seeds):
            raise ValueError("Tracker seeds must differ between main repetitions.")
    for repetition in repetitions:
        runs = [run for run in protocol["runs"] if run["repetition"] == repetition]
        hosts = {run["host"] for run in runs}
        hosts.update(trackers[d, repetition]["host"] for d in (2, 3))
        if len(hosts) != 1:
            raise ValueError(
                "A repetition's trackers and six conditions share one host."
            )
        seed = runs[0]["seed"]
        if (
            type(seed) is not int
            or not 0 <= seed <= 2**32 - protocol["config"]["n_envs"]
        ):
            raise ValueError("Policy seed blocks must fit NumPy's 32-bit seed range.")


def _pretrain_tracker(record, navigation_config):
    torch.set_num_threads(navigation_config["torch_threads"])
    path = Path(record["path"])
    if not path.exists():
        pretrain(PretrainingConfig(**record["config"]), path)
    _, _, actual = load_checkpoint(path)
    actual_config = {**asdict(actual), "grid_shape": list(actual.grid_shape)}
    if actual_config != record["config"]:
        raise ValueError(
            f"{path}: tracker configuration differs from its planned seed."
        )
    result = tracker_record(
        path,
        record["dimensions"],
        NavigationConfig(**navigation_config),
        navigation_config["holdout_count"],
        (),
    )
    return {**record, "metrics": result["metrics"]}


def _check_archives(root, protocol, run):
    expected = {f"policy_{step}_steps.zip" for step in protocol["save_steps"]}
    expected.add("policy.zip")
    actual = {path.name for path in (root / run["directory"]).glob("policy*.zip")}
    if actual != expected:
        raise ValueError(
            f"{run['directory']}: the planned policy archives are incomplete."
        )


def _train_run(root, protocol, run):
    output = root / run["directory"]
    if (output / "training.json").exists():
        read_training(root, protocol, run)
        _check_archives(root, protocol, run)
        return run["directory"]
    train(
        Path(run["checkpoint"]),
        run["agent"],
        output,
        total_steps=protocol["total_steps"],
        config=replace(NavigationConfig(**protocol["config"]), seed=run["seed"]),
        save_steps=protocol["save_steps"],
    )
    return run["directory"]


def require_all_training(root, protocol):
    """Require completion metadata for every planned run, including other hosts."""
    for record in protocol["trackers"]:
        if record["metrics"] is None:
            raise ValueError("All planned tracker results must arrive before scoring.")
    for run in protocol["runs"]:
        read_training(root, protocol, run)


def _score_run(root, protocol, run):
    output = root / run["directory"]
    path = output / "evaluation-held_out.json"
    tracker = next(
        item
        for item in protocol["trackers"]
        if (item["dimensions"], item["repetition"])
        == (run["dimensions"], run["repetition"])
    )
    started = perf_counter()
    if not path.exists():
        evaluate_run(
            output,
            path,
            split="held_out",
            count=protocol["evaluation"]["count"],
            seed=protocol["evaluation"]["seed"],
        )
    _load_run(root, protocol, run, tracker)
    return {"run": run["directory"], "evaluation_seconds": perf_counter() - started}


def run_study(protocol_path, stage):
    """Run only this host's assignments; never score as a side effect of training."""
    protocol_path = Path(protocol_path)
    root = protocol_path.parent
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    _validate_plan(protocol)
    validate_save_steps(
        protocol["save_steps"],
        protocol["total_steps"],
        protocol["config"]["n_envs"] * protocol["config"]["n_steps"],
    )
    if software_versions() != protocol["software"]:
        raise ValueError("Installed runtime versions differ from the recorded study.")
    host = platform.node()
    runs = [
        run for run in protocol["runs"] if run["host"].casefold() == host.casefold()
    ]
    if stage not in ("train", "evaluate") or not runs:
        raise ValueError("Choose train/evaluate on a host assigned in this protocol.")
    host = runs[0]["host"]
    if stage == "evaluate":
        require_all_training(root, protocol)
        for run in runs:
            _check_archives(root, protocol, run)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = str(protocol["config"]["torch_threads"])
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=protocol["workers"]) as pool:
        if stage == "train":
            indices = [
                i for i, row in enumerate(protocol["trackers"]) if row["host"] == host
            ]
            records = [protocol["trackers"][i] for i in indices]
            for index, result in zip(
                indices,
                pool.map(_pretrain_tracker, records, repeat(protocol["config"])),
            ):
                protocol["trackers"][index] = result
                _write_protocol(protocol_path, protocol)
                print(
                    json.dumps(
                        {"tracker": result["path"], "metrics": result["metrics"]}
                    ),
                    flush=True,
                )
            operation = _train_run
        else:
            operation = _score_run
        completed = []
        for result in pool.map(operation, repeat(root), repeat(protocol), runs):
            completed.append(result)
            print(json.dumps({stage: result}), flush=True)
    protocol.setdefault("execution", {}).setdefault(host, {}).setdefault(
        stage,
        {"wall_seconds": perf_counter() - started, "runs": completed},
    )
    _write_protocol(protocol_path, protocol)
    return protocol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("--stage", choices=("train", "evaluate"), required=True)
    arguments = parser.parse_args()
    run_study(arguments.protocol, arguments.stage)


if __name__ == "__main__":
    main()
