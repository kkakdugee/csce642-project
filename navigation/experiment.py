"""Record and run one matched six-condition navigation pilot."""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from importlib.metadata import version
from pathlib import Path
from platform import python_version
from time import perf_counter

import torch

from navigation.envs.room import RoomEnv
from navigation.evaluate_policy import evaluate_run
from navigation.observations import AGENTS
from navigation.pretrain import load_checkpoint
from navigation.train_policy import NavigationConfig, train


def check_previous_tasks(room, previous_evaluations):
    """Reject a reservation overlapping tasks used in earlier development checks."""
    reserved = set(room.task_pairs(room.holdout_count))
    for path in previous_evaluations:
        previous = json.loads(Path(path).read_text(encoding="utf-8"))
        settings = previous["settings"]
        if len(settings["grid_shape"]) != len(room.grid_shape):
            continue
        if (
            tuple(settings["grid_shape"]) != room.grid_shape
            or settings["step_size"] != room.step_size
        ):
            raise ValueError("Previous evaluation geometry differs from the pilot.")
        old_room = RoomEnv(
            grid_shape=settings["grid_shape"],
            step_size=settings["step_size"],
            goal_radius=settings["goal_radius"],
            holdout_seed=settings["holdout_seed"],
            holdout_count=settings["holdout_count"],
        )
        offset = old_room.holdout_count if previous["split"] == "development" else 0
        used = old_room.task_pairs(offset + previous["task_count"])[offset:]
        if reserved.intersection(used):
            raise ValueError(
                f"Held-out pairs overlap {path}; choose another split seed."
            )


def tracker_record(path, dimensions, config, evaluation_count, previous_evaluations):
    """Inspect the existing tracker and check the reserved/development task split."""
    path = Path(path).resolve()
    _, _, tracker_config = load_checkpoint(path)
    if len(tracker_config.grid_shape) != dimensions:
        raise ValueError(f"{path} is not a {dimensions}D tracker.")
    room = RoomEnv(
        grid_shape=tracker_config.grid_shape,
        step_size=tracker_config.step_size,
        goal_radius=config.goal_radius,
        holdout_seed=config.holdout_seed,
        holdout_count=config.holdout_count,
    )
    room.task_pairs(config.holdout_count + evaluation_count)
    check_previous_tasks(room, previous_evaluations)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    return {
        "dimensions": dimensions,
        "repetition": 0,
        "path": str(path),
        "config": asdict(tracker_config),
        "metrics": saved["metrics"],
    }


def prepare_pilot(
    output: Path,
    checkpoints: dict,
    *,
    config: NavigationConfig,
    total_steps: int,
    save_every: int,
    evaluation_count: int,
    evaluation_seed: int = 0,
    workers: int = 3,
    previous_evaluations=(),
) -> Path:
    """Validate inputs and save the complete pilot protocol before training."""
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"{output} already exists; choose a new pilot directory.")
    if set(checkpoints) != {2, 3}:
        raise ValueError("The pilot needs one 2D and one 3D tracker.")
    if (
        min(
            total_steps,
            save_every,
            evaluation_count,
            workers,
            config.holdout_count,
            config.n_envs,
            config.n_steps,
        )
        < 1
    ):
        raise ValueError(
            "Budgets, workers, rollout sizes and holdout count must be positive."
        )
    rollout = config.n_envs * config.n_steps
    if total_steps % rollout or save_every % rollout or total_steps % save_every:
        raise ValueError(
            "Pilot steps and save intervals must be whole, equally spaced rollouts."
        )
    if (
        not 0 <= evaluation_seed < 2**32
        or not 0 <= config.seed <= 2**32 - config.n_envs
    ):
        raise ValueError(
            "Policy and evaluation seeds must fit NumPy's 32-bit seed range."
        )
    trackers = [
        tracker_record(
            checkpoints[d], d, config, evaluation_count, previous_evaluations
        )
        for d in (2, 3)
    ]
    left, right = (record["config"] for record in trackers)
    if (
        left["grid_shape"] != right["grid_shape"][:2]
        or left["step_size"] != right["step_size"]
    ):
        raise ValueError(
            "The trackers must share horizontal geometry and movement distance."
        )
    runs = [
        {
            "dimensions": record["dimensions"],
            "agent": agent,
            "repetition": 0,
            "seed": config.seed,
            "checkpoint": record["path"],
            "directory": f"{record['dimensions']}d-{agent}",
        }
        for record in trackers
        for agent in AGENTS
    ]
    protocol = {
        "kind": "pilot",
        "total_steps": total_steps,
        "save_every": save_every,
        "config": asdict(config),
        "evaluation": {
            "split": "development",
            "count": evaluation_count,
            "seed": evaluation_seed,
        },
        "workers": workers,
        "trackers": trackers,
        "runs": runs,
        "prior_evaluations": [
            str(Path(path).resolve()) for path in previous_evaluations
        ],
        "prior_overlap": 0,
        "software": {
            "python": python_version(),
            **{
                name: version(name)
                for name in ("torch", "numpy", "sb3-contrib", "stable-baselines3")
            },
        },
        "stop": (
            "Finish these six runs and their development report; "
            "propose the main budget afterwards."
        ),
    }
    output.mkdir(parents=True)
    path = output / "protocol.json"
    with path.open("x", encoding="utf-8") as stream:
        json.dump(protocol, stream, indent=2)
        stream.write("\n")
    return path


def run_condition(root, protocol, run):
    """Train and evaluate one condition in its own worker process."""
    output = Path(root) / run["directory"]
    config = replace(NavigationConfig(**protocol["config"]), seed=run["seed"])
    metrics = train(
        Path(run["checkpoint"]),
        run["agent"],
        output,
        total_steps=protocol["total_steps"],
        config=config,
        save_every=protocol["save_every"],
    )
    evaluation = protocol["evaluation"]
    started = perf_counter()
    result = evaluate_run(
        output,
        output / f"evaluation-{evaluation['split']}.json",
        split=evaluation["split"],
        count=evaluation["count"],
        seed=evaluation["seed"],
    )
    return {
        "run": run["directory"],
        "training_seconds": metrics["training_seconds"],
        "evaluation_seconds": perf_counter() - started,
        "checkpoints": len(result["checkpoints"]),
    }


def run_pilot(protocol_path: Path) -> dict:
    """Execute new runs in the recorded pilot, preserving explicitly reused results."""
    protocol_path = Path(protocol_path)
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol["kind"] != "pilot" or protocol["evaluation"]["split"] != "development":
        raise ValueError("This launcher runs development pilots only.")
    for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[variable] = str(protocol["config"]["torch_threads"])
    completed = []
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=protocol["workers"]) as pool:
        futures = [
            pool.submit(run_condition, protocol_path.parent, protocol, run)
            for run in protocol["runs"]
            if not run.get("reuse", False)
        ]
        for future in as_completed(futures):
            result = future.result()
            completed.append(result)
            print(json.dumps(result), flush=True)
    # Timing belongs with the recorded campaign, rather than another status file.
    protocol["execution"] = {
        "wall_seconds": perf_counter() - started,
        "runs": sorted(completed, key=lambda item: item["run"]),
    }
    protocol_path.write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    return protocol


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tracker-2d", type=Path, required=True)
    parser.add_argument("--tracker-3d", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=512_000)
    parser.add_argument("--save-every", type=int, default=51_200)
    parser.add_argument("--holdout-count", type=int, default=500)
    parser.add_argument("--holdout-seed", type=int, default=642)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--seed", type=int, default=10_000)
    parser.add_argument("--evaluation-seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--ent-coef", type=float, default=0.0)
    parser.add_argument("--previous-evaluation", type=Path, action="append", default=[])
    args = parser.parse_args()
    if not 0 <= args.ent_coef < float("inf"):
        parser.error("--ent-coef must be finite and nonnegative.")
    protocol = prepare_pilot(
        args.output,
        {2: args.tracker_2d, 3: args.tracker_3d},
        config=NavigationConfig(
            seed=args.seed,
            holdout_seed=args.holdout_seed,
            holdout_count=args.holdout_count,
            ent_coef=args.ent_coef,
        ),
        total_steps=args.steps,
        save_every=args.save_every,
        evaluation_count=args.episodes,
        evaluation_seed=args.evaluation_seed,
        workers=args.workers,
        previous_evaluations=args.previous_evaluation,
    )
    print(f"Recorded {protocol}", flush=True)
    run_pilot(protocol)


if __name__ == "__main__":
    main()
