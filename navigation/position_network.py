"""Estimate place-cell activity from a starting cue and measured displacements."""

from torch import Tensor, nn


class PositionNetwork(nn.Module):
    """A single-layer tracker. The caller holds recurrent state for each episode."""

    def __init__(
        self,
        *,
        dimensions: int,
        n_cells: int,
        hidden_size: int,
        recurrent_type: str = "gru",
    ):
        super().__init__()
        if dimensions not in (2, 3):
            raise ValueError("dimensions must be 2 or 3.")
        if n_cells < 1 or hidden_size < 1:
            raise ValueError("n_cells and hidden_size must be positive.")
        if recurrent_type not in ("rnn", "gru"):
            raise ValueError("recurrent_type must be 'rnn' or 'gru'.")

        # These attribute names are saved in checkpoints. Construction order also
        # determines the initial weights drawn from the seeded random stream.
        self.cue_encoder = nn.Linear(n_cells, hidden_size)
        recurrent = nn.GRU if recurrent_type == "gru" else nn.RNN
        self.recurrent = recurrent(dimensions, hidden_size, batch_first=True)
        self.readout = nn.Linear(hidden_size, n_cells)

    def initial_state(self, initial_code: Tensor) -> Tensor:
        """Start a new episode from a (batch, cells) cue, before any movement."""
        return self.cue_encoder(initial_code).tanh()

    def predict_place_cells(self, activity: Tensor) -> Tensor:
        """Decode cue or movement activity into probabilities over place cells."""
        logits = self.readout(activity)
        return logits.softmax(dim=-1)

    def step(self, displacement: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        """Advance one (batch, dimensions) move. Return new state and prediction."""
        activity = self.sequence_activity(displacement.unsqueeze(1), state)
        next_state = activity[:, 0]
        return next_state, self.predict_place_cells(next_state)

    def sequence_activity(self, displacements: Tensor, state: Tensor) -> Tensor:
        """Return the hidden state after each move, before applying the readout."""
        if displacements.ndim != 3:
            raise ValueError("displacements must have shape (batch, time, dimensions).")
        # PyTorch expects a layer axis on the initial state.
        activity, _ = self.recurrent(displacements, state.unsqueeze(0))
        return activity

    def forward(
        self, initial_code: Tensor, displacements: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Return activity (B, T, hidden_size) and predictions (B, T, n_cells)."""
        state = self.initial_state(initial_code)
        activity = self.sequence_activity(displacements, state)
        return activity, self.predict_place_cells(activity)
