"""Evaluate saved recurrent policies on shared held-out or development tasks."""

import argparse
import json
import operator
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.utils import check_for_correct_spaces, set_random_seed

from navigation.observations import make_agent_env


def evaluate_episodes(model, env, tasks, *, seed: int) -> dict:
    """Sample actions, resetting policy memory for each explicit start/goal pair."""
    if not tasks:
        raise ValueError("Evaluation needs at least one task.")
    # Loading a policy restores its training seed. Override it for evaluation.
    set_random_seed(seed)
    episodes = []
    for start, goal in tasks:
        observation, _ = env.reset(options={"start_cell": start, "goal_cell": goal})
        state = None
        episode_start = np.ones(1, dtype=bool)
        while True:
            action, state = model.predict(
                observation,
                state=state,
                episode_start=episode_start,
                deterministic=False,
            )
            observation, _, terminated, truncated, info = env.step(action)
            episode_start[:] = False
            if terminated or truncated:
                break
        episodes.append(
            {"success": bool(info["is_success"]), "steps": int(info["elapsed_steps"])}
        )
    return {
        "success_rate": sum(episode["success"] for episode in episodes) / len(episodes),
        "mean_steps": sum(episode["steps"] for episode in episodes) / len(episodes),
        "episodes": episodes,
    }


def evaluate_archive(path: Path, *, split: str, count: int, seed: int) -> tuple:
    """Rebuild one archive's environment and score a prefix of its task split."""
    count = operator.index(count)
    if count < 1:
        raise ValueError("count must be positive.")
    if split not in ("held_out", "development"):
        raise ValueError("split must be 'held_out' or 'development'.")
    model = RecurrentPPO.load(path, device="cpu")
    if split == "held_out" and model.navigation.get("holdout_count", 0) == 0:
        raise ValueError("This archive records no training holdout; use development.")
    env = make_agent_env(**model.navigation)
    try:
        check_for_correct_spaces(env, model.observation_space, model.action_space)
        room = env.unwrapped
        if split == "held_out" and count > room.holdout_count:
            raise ValueError("count exceeds the archive's reserved held-out tasks.")
        offset = 0 if split == "held_out" else room.holdout_count
        tasks = room.task_pairs(offset + count)[offset:]
        scores = evaluate_episodes(model, env, tasks, seed=seed)
        settings = model.navigation | {
            "grid_shape": list(room.grid_shape),
            "step_size": room.step_size,
            "holdout_seed": room.holdout_seed,
            "holdout_count": room.holdout_count,
            "training_seed": model.seed,
            "n_envs": model.n_envs,
            "n_steps": model.n_steps,
            "n_epochs": model.n_epochs,
        }
        row = {
            "archive": Path(path).name,
            "num_timesteps": model.num_timesteps,
            "_n_updates": model._n_updates,
            **scores,
        }
        return settings, row
    finally:
        env.close()


def evaluate_run(run: Path, output: Path, *, split: str, count: int, seed: int) -> dict:
    """Evaluate every periodic/final policy and write one new results file."""
    run, output = Path(run), Path(output)
    if output.exists():
        raise FileExistsError(f"{output} already exists; choose a new results file.")
    paths = list(run.glob("policy_*_steps.zip"))
    if (run / "policy.zip").is_file():
        paths.append(run / "policy.zip")
    if not paths:
        raise FileNotFoundError(f"No policy archives found in {run}.")

    torch.set_num_threads(1)
    settings = None
    rows = []
    for path in paths:
        archive_settings, row = evaluate_archive(
            path, split=split, count=count, seed=seed
        )
        if settings is not None and settings != archive_settings:
            raise ValueError(f"{path} has different training/environment settings.")
        settings = archive_settings
        rows.append(row)
    rows.sort(key=lambda row: (row["num_timesteps"], row["_n_updates"], row["archive"]))
    result = {
        "settings": settings,
        "split": split,
        "task_count": count,
        "evaluation_seed": seed,
        "deterministic": False,
        "checkpoints": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Directory containing policy archives.")
    parser.add_argument(
        "--split", choices=("held_out", "development"), default="held_out"
    )
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0, help="Action-sampling seed.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.run / f"evaluation-{args.split}.json"
    started = perf_counter()
    result = evaluate_run(
        args.run, output, split=args.split, count=args.episodes, seed=args.seed
    )
    seconds = perf_counter() - started
    steps = sum(
        episode["steps"] for row in result["checkpoints"] for episode in row["episodes"]
    )
    print(
        json.dumps(
            {
                "output": str(output),
                "checkpoints": len(result["checkpoints"]),
                "seconds": seconds,
                "steps_per_second": steps / seconds,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
