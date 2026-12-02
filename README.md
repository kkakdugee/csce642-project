# 2D and 3D Navigation

<<<<<<< Updated upstream
This project compares three navigation agents in 2D and 3D. Two use learned
position representations; the RL-only baseline learns from cues and movement.
=======
Aaron Kim and Renjie Li. Course project for CSCE 642: Deep Reinforcement Learning.

[Banino et al. (2018)](https://doi.org/10.1038/s41586-018-0102-6) trained a
recurrent network to track position from movement, and found that a navigation
agent did better when given the network's internal activity than when given its
predictions. We test whether that holds in a simpler task, and whether it
carries over from a 2D room to a 3D one.

The position network is a small GRU. From a starting location and the agent's
movements, it predicts the activity of place cells, units that each respond near
one spot in the room. It is pretrained on random walks and then kept fixed.
Activity maps of all its units:
[2D](figures/activity-2d.png),
[3D](figures/activity-3d.png).

In the navigation task the agent is shown a random goal, placed at a random
start, and has 100 steps to get there. It never sees its coordinates. Each step
costs 0.01, a step toward the goal earns 0.05 (a step away loses it), and
reaching the goal earns 1. We train three agents with recurrent PPO
([diagram](reports/main-progress005/agents.png)):

- Internal activity (`internal`): the policy reads the hidden state of the
  position network.
- Predicted place cells (`predicted`): the policy reads the network's predicted
  place-cell activity.
- RL only (`rl_only`): there is no position network. The policy gets its start
  location once and after that only its own movements.

## Results

The internal-activity agent learned fastest in both rooms. Both agents with a
position network finished at 98 to 100% success. RL only reached 77% in 2D and
10% in 3D.

| Room | Agent | Training steps to 90% success | Final success |
|---|---|---:|---:|
| 2D | Internal activity | 6,758 | 100.0% |
| 2D | Predicted place cells | 13,107 | 99.9% |
| 2D | RL only | not reached | 76.6% |
| 3D | Internal activity | 16,384 | 98.6% |
| 3D | Predicted place cells | 39,731 | 98.0% |
| 3D | RL only | not reached | 10.2% |

Numbers are means over five training runs, measured on 500 start and goal pairs
held out of training. Final success is after 512,000 training steps.

![Learning curves in the 2D room](figures/learning-curves-2d.png)

![Learning curves in the 3D room](figures/learning-curves-3d.png)

Paths on the same five held-out pairs after 8,192 training steps in 2D and
12,288 in 3D, from the first training run:

![Paths in the 2D room](figures/paths-2d.png)

![Paths in the 3D room](figures/paths-3d.png)
>>>>>>> Stashed changes

## Setup

Use Python 3.11 or newer. Create an environment with `python -m venv .venv`,
then activate it:

- PowerShell: `.venv\Scripts\Activate.ps1`
- macOS/Linux: `source .venv/bin/activate`

Install the project with `python -m pip install -e .`.

## Pretrain the position networks

```sh
python -m navigation.pretrain --grid-shape 25 25 --step-size "0.166666666666667" --n-cells 64 --sequence-length 100 --train-batches 30000 --output runs/position-2d-gru-30k.pt
python -m navigation.pretrain --grid-shape 25 25 25 --step-size "0.166666666666667" --n-cells 64 --sequence-length 100 --train-batches 30000 --output runs/position-3d-gru-30k.pt
```

These commands train separate 2D and 3D GRUs, report validation loss and position
error, and save reusable checkpoints. Keep the quoted step size to match the
existing checkpoints. Use `--help` for other settings.

## Train a navigation policy

```sh
python -m navigation.train_policy --checkpoint runs/position-2d-gru-30k.pt --agent internal --steps 2048 --seed 0 --output runs/policy-2d-internal-smoke
```

Choose `internal`, `predicted`, or `rl_only`. Use the 3D tracker checkpoint for
3D training. The example is a short integration check, not a learning comparison.
Shared CPU settings are in [NavigationConfig](navigation/train_policy.py).

Before comparison training, choose one `--holdout-count` and `--holdout-seed`
for all runs. Training excludes those start–goal pairs and saves the split
settings in each archive. The default count of zero is for development only.

Observations and rewards stay unnormalized, and tracker weights stay frozen.
Learning-speed differences may reflect input scale as well as representation.

Use a fresh output directory. The final policy is `policy.zip`; `--save-every`
controls periodic saves. PPO rounds the requested `--steps` up to whole rollouts.

The archive stores environment arguments in `model.navigation`, including the
tracker path. Keep that tracker file. Reload with `RecurrentPPO.load`, and pass
`state` and `episode_start` when predicting; see the
[RecurrentPPO API](https://sb3-contrib.readthedocs.io/en/master/modules/ppo_recurrent.html).

## Evaluate policies

```sh
python -m navigation.evaluate_policy runs/policy-2d-internal-smoke --split development --episodes 4 --seed 0
```

Use `--split held_out` for policies trained with reserved pairs. It uses the saved
split settings; `--episodes` cannot exceed the reserved count. Development tasks
follow the reserved pairs and are separate from them. Keep held-out results out
of settings selection.

The command evaluates every periodic and final archive with sampled actions and
the same action seed. It writes success rate, mean steps across all episodes,
and episode outcomes to `evaluation-<split>.json`. Failures count at the step
limit. Existing results are protected; use `--output` for another file.

Each row keeps its archive name, step count and update count. Match both counts
when comparing agents: periodic and final saves can share a step count but have
different completed updates.

## Open the simulator

```sh
python -m navigation.visualize runs/position-2d-gru-30k.pt
```

Use the 3D checkpoint to open a 3D room.

- **Space** plays or pauses; **arrow keys** move.
- In 3D, drag to rotate and use **Page Up/Down** to change height.
- **Measured** shows recorded activity; **Target** shows expected place-cell activity.
- **New episode** keeps measurements; **Clear maps** restarts them.
- **Ctrl+C** in the terminal stops the server.

Gray bins have no measurements or an undefined correlation. The 3D maps show
the current height slice. Map reference: [spatial-codes](https://github.com/kkakdugee/spatial-codes).
