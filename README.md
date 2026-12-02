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

## Usage

Pretrain the position network, train a policy on it, and score the saved
policies on the held-out pairs:

```sh
python -m navigation.pretrain --grid-shape 25 25 --step-size "0.166666666666667" --n-cells 64 --sequence-length 100 --train-batches 30000 --output runs/position-2d.pt
python -m navigation.train_policy --checkpoint runs/position-2d.pt --agent internal --steps 512000 --holdout-count 500 --holdout-seed 642 --progress-reward 0.05 --output runs/2d-internal
python -m navigation.evaluate_policy runs/2d-internal --episodes 500
```

These are the settings used for the results above. `--agent` takes `internal`,
`predicted` or `rl_only`, and `--grid-shape 25 25 25` gives the 3D room. Scores
for every saved policy are written to `evaluation-held_out.json` in the run
folder.

Everything runs on the CPU. On our desktops pretraining took 7 to 21 minutes and
a policy run between half an hour and three and a half hours. For a quick test,
lower `--train-batches` and `--steps`.
