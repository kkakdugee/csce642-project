# csce-642-final-project

This project studies how a recurrent network tracks position from movement in
2D and 3D navigation tasks.

## Setup

With Python 3.11 or newer, run `python -m venv .venv`. Activate it with
`.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate`
on macOS or Linux. Then run `python -m pip install -e .`.

## Usage

```python
from navigation.envs.room import RoomEnv

env = RoomEnv(grid_shape=(11, 11))
env.reset(seed=0)
observation, reward, terminated, truncated, info = env.step(0)  # Move along +x.
env.close()
```

The [position network](navigation/position_network.py) takes a starting cue
and a sequence of displacements and predicts place-cell activity at each step.

## Position-network pretraining

```sh
python -m navigation.pretrain --grid-shape 25 25 --step-size "0.166666666666667" --n-cells 64 --sequence-length 100 --train-batches 30000 --output runs/position-2d-gru-30k.pt
python -m navigation.pretrain --grid-shape 25 25 25 --step-size "0.166666666666667" --n-cells 64 --sequence-length 100 --train-batches 30000 --output runs/position-3d-gru-30k.pt
```

Each CPU run trains a GRU on the starting cue and subsequent moves. These
commands use 64 place cells, 100-step walks and 30,000 batches in both dimensions.
The quoted step size matches the saved checkpoints and avoids shell rounding.
Validation reports held-out cross-entropy, mean position error, final-step
error, and cue-only error. The decoder selects the reachable grid position
whose place-cell code minimizes KL(predicted activity || candidate code).
It is used to evaluate and display position. Policies receive the learned
activity directly through the observation wrapper.
Use `--help` for settings. `navigation.pretrain.load_checkpoint(path)` returns
the trained model, place-cell population, and configuration. Checkpoints record
their recurrent type; older checkpoints without that field load as plain RNNs.
The `position_decoder` metric identifies the new decoding rule. Earlier
checkpoints recorded errors using the probability-weighted cell centers.

## Live navigation simulator

```sh
python -m navigation.visualize runs/position-2d-gru-30k.pt
```

The simulator opens paused with just the start location recorded. Press
**Play random walk** or **Space** to watch the maps form as the agent moves, and
use the arrows to steer. For 3D, open `runs/position-3d-gru-30k.pt`, drag to
rotate the room, and use **Page Up/Down** to move along z. Ctrl+C in the
terminal stops the server.

Choose a place cell or recurrent unit to inspect its field and spatial
autocorrelogram, as in [spatial-codes](https://github.com/kkakdugee/spatial-codes).
Changing the selected unit shows another unit's responses from the same walk.
Repeated visits update the average activity at a location in **Measured**. **Target** shows
the known target place field. **New episode** keeps the measured maps.
**Clear maps** pauses and restarts them at the current location.
Gray marks unvisited locations or undefined correlations. In 3D the maps
follow the current z slice.
