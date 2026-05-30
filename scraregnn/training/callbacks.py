"""Training callbacks."""
from __future__ import annotations


class EarlyStopping:
    """Stop training when validation metric stops improving.

    Parameters
    ----------
    patience  : int   – epochs to wait without improvement
    min_delta : float – minimum change to qualify as improvement
    mode      : 'max' | 'min'
    """

    def __init__(
        self,
        patience: int = 20,
        min_delta: float = 1e-4,
        mode: str = "max",
    ) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self._best: float | None = None
        self._counter = 0
        self.stopped_epoch: int | None = None

    @property
    def improved(self) -> bool:
        return self._counter == 0

    def step(self, value: float, epoch: int) -> bool:
        """Return True if training should stop."""
        if self._best is None:
            self._best = value
            self._counter = 0
            return False

        if self.mode == "max":
            delta = value - self._best
        else:
            delta = self._best - value

        if delta >= self.min_delta:
            self._best = value
            self._counter = 0
        else:
            self._counter += 1

        if self._counter >= self.patience:
            self.stopped_epoch = epoch
            return True
        return False

    @property
    def best(self) -> float | None:
        return self._best
