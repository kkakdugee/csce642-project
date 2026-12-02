"""Train recurrent navigation policies on raw, unnormalized observations.

All agents use the same PPO and LSTM settings. This compares representations as
supplied; later learning-speed differences may include effects of input scale.
"""

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import torch
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.logger import configure

from navigation.observations import AGENTS, make_agent_env


@dataclass(frozen=True)
class NavigationConfig:
    """Untuned PPO defaults and explicit room/CPU settings, shared by all agents."""

    seed: int = 0
    n_envs: int = 8
    torch_threads: int = 1
    n_steps: int = 128
    batch_size: int = 128
    n_epochs: int = 10
    learning_rate: float = 0.0003
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    lstm_hidden_size: int = 256
    goal_radius: float = 0.25
    max_episode_steps: int = 100
    goal_reward: float = 1.0
    step_penalty: float = 0.01
    holdout_seed: int = 0
    holdout_count: int = 0
    progress_reward: float = 0.0

    def build_model(self, checkpoint: Path, agent: str) -> RecurrentPPO:
        """Build a policy and its vector environment; the caller must close it."""
        if self.n_envs < 1:
            raise ValueError("n_envs must be positive.")
        torch.set_num_threads(self.torch_threads)

        # These are also the arguments needed to rebuild the environment on load.
        environment_settings = {
            "checkpoint": str(Path(checkpoint).resolve()),
            "agent": agent,
            "goal_radius": self.goal_radius,
            "max_episode_steps": self.max_episode_steps,
            "goal_reward": self.goal_reward,
            "step_penalty": self.step_penalty,
            "holdout_seed": self.holdout_seed,
            "holdout_count": self.holdout_count,
            "progress_reward": self.progress_reward,
        }
        env = make_vec_env(
            make_agent_env,
            n_envs=self.n_envs,
            seed=self.seed,
            env_kwargs=environment_settings,
        )
        try:
            model = RecurrentPPO(
                "MultiInputLstmPolicy",
                env,
                learning_rate=self.learning_rate,
                n_steps=self.n_steps,
                batch_size=self.batch_size,
                n_epochs=self.n_epochs,
                gamma=self.gamma,
                gae_lambda=self.gae_lambda,
                clip_range=self.clip_range,
                clip_range_vf=None,
                normalize_advantage=True,
                ent_coef=self.ent_coef,
                vf_coef=self.vf_coef,
                max_grad_norm=self.max_grad_norm,
                target_kl=None,
                policy_kwargs={
                    "net_arch": {"pi": [64, 64], "vf": [64, 64]},
                    "activation_fn": torch.nn.Tanh,
                    "lstm_hidden_size": self.lstm_hidden_size,
                    "n_lstm_layers": 1,
                    "shared_lstm": False,
                    "enable_critic_lstm": True,
                },
                seed=self.seed,
                device="cpu",
                verbose=1,
            )
        except BaseException:
            env.close()
            raise

        # SB3 saves custom model attributes in its native archive. Keep the
        # tracker/agent association there instead of a separate config file.
        model.navigation = environment_settings
        return model


def validate_save_steps(
    save_steps: Sequence[int], total_steps: int, rollout: int
) -> tuple[int, ...]:
    """Validate an explicit checkpoint schedule against a whole-rollout budget."""
    if type(rollout) is not int or rollout < 1:
        raise ValueError("rollout must be a positive integer.")
    if type(total_steps) is not int or total_steps < 1 or total_steps % rollout:
        raise ValueError("total_steps must be a positive whole number of rollouts.")
    steps = tuple(save_steps)
    if not steps or any(type(step) is not int or step < 1 for step in steps):
        raise ValueError("save_steps must contain positive integers.")
    if steps != tuple(sorted(set(steps))):
        raise ValueError("save_steps must be sorted and unique.")
    if any(step % rollout or step > total_steps for step in steps):
        raise ValueError("save_steps must be whole rollouts within total_steps.")
    return steps


class _ScheduledCheckpointCallback(CheckpointCallback):
    def __init__(self, save_steps: Sequence[int], output: Path):
        super().__init__(save_freq=1, save_path=str(output), name_prefix="policy")
        self.save_steps = frozenset(save_steps)

    def _on_step(self) -> bool:
        if self.num_timesteps in self.save_steps:
            return super()._on_step()
        return True


def train(
    checkpoint: Path,
    agent: str,
    output: Path,
    *,
    total_steps: int,
    config: NavigationConfig,
    save_every: int = 100_000,
    save_steps: Sequence[int] | None = None,
) -> dict:
    """Train, save the final policy, report actual work, and close the environment.

    PPO completes whole rollouts of n_envs * n_steps transitions. The requested
    budget is therefore a lower bound; the returned step count is the actual one.
    Explicit save_steps override save_every and require a whole-rollout budget.
    """
    if total_steps < 1 or (save_steps is None and save_every < 1):
        raise ValueError("total_steps and save_every must be positive.")
    if save_steps is not None:
        save_steps = validate_save_steps(
            save_steps, total_steps, config.n_envs * config.n_steps
        )

    output = Path(output)
    if any(output.glob("policy*.zip")) or any(
        (output / name).exists() for name in ("progress.json", "training.json")
    ):
        raise FileExistsError(
            f"{output} already contains training files; choose a new directory."
        )
    output.mkdir(parents=True, exist_ok=True)
    model = config.build_model(checkpoint, agent)
    env = model.get_env()
    logger = None
    try:
        logger = configure(str(output), ["json"])
        model.set_logger(logger)
        if save_steps is None:
            # Callbacks count vector steps, each containing n_envs transitions.
            # Round up so a checkpoint never precedes its requested interval.
            save_frequency = (save_every + config.n_envs - 1) // config.n_envs
            callback = CheckpointCallback(
                save_freq=save_frequency,
                save_path=str(output),
                name_prefix="policy",
            )
        else:
            callback = _ScheduledCheckpointCallback(save_steps, output)
        started = perf_counter()
        model.learn(total_timesteps=total_steps, callback=callback)
        training_seconds = perf_counter() - started
        model.save(output / "policy.zip")

        policy_parameters = sum(
            parameter.numel() for parameter in model.policy.parameters()
        )
        trainable_parameters = sum(
            parameter.numel()
            for parameter in model.policy.parameters()
            if parameter.requires_grad
        )
        tracker = env.get_attr("model")[0]
        tracker_parameters = 0
        if tracker is not None:
            tracker_parameters = sum(
                parameter.numel() for parameter in tracker.parameters()
            )

        metrics = {
            "agent": agent,
            "dimensions": len(env.get_attr("grid_shape")[0]),
            "requested_steps": total_steps,
            "steps": model.num_timesteps,
            "training_seconds": training_seconds,
            "steps_per_second": model.num_timesteps / training_seconds,
            "policy_parameters": policy_parameters,
            "tracker_parameters": tracker_parameters,
            "trainable_parameters": trainable_parameters,
            "torch_threads": torch.get_num_threads(),
            "device": "cpu",
        }
        with (output / "training.json").open("x", encoding="utf-8") as stream:
            json.dump(metrics, stream, indent=2)
            stream.write("\n")
        return metrics
    finally:
        if logger is not None:
            logger.close()
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--agent", choices=(*AGENTS, "coordinates"), required=True)
    parser.add_argument("--output", type=Path, required=True, help="Policy directory.")
    parser.add_argument(
        "--steps", type=int, required=True, help="Transitions; rounded up to a rollout."
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--holdout-seed", type=int, default=0)
    parser.add_argument(
        "--progress-reward",
        type=float,
        default=0.0,
        help="Diagnostic reward per Manhattan cell gained toward the goal.",
    )
    parser.add_argument(
        "--holdout-count",
        type=int,
        default=0,
        help="Reserve this many task pairs before training; zero for development.",
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=100_000,
        help="Checkpoint interval in transitions, rounded up to a vector step.",
    )
    parser.add_argument(
        "--save-steps",
        type=int,
        nargs="+",
        help="Explicit rollout-aligned checkpoint steps; overrides --save-every.",
    )
    args = parser.parse_args()

    config = NavigationConfig(
        seed=args.seed,
        n_envs=args.n_envs,
        holdout_seed=args.holdout_seed,
        holdout_count=args.holdout_count,
        progress_reward=args.progress_reward,
    )
    metrics = train(
        args.checkpoint,
        args.agent,
        args.output,
        total_steps=args.steps,
        config=config,
        save_every=args.save_every,
        save_steps=args.save_steps,
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
