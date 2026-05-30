"""FIFO rare-cell memory bank for supervised contrastive learning.

Embeddings are stored detached.  The bank is disabled during warm-up epochs.
dim is inferred lazily from the first enqueue call.
"""
from __future__ import annotations

import torch


class RareMemoryBank:
    """Fixed-size FIFO queue for rare-cell embeddings.

    Parameters
    ----------
    size   : int – maximum number of embeddings stored
    device : str – 'cpu' or 'cuda:X'
    """

    def __init__(self, size: int = 256, device: str = "cpu") -> None:
        self.size = size
        self.device = device
        self._bank: torch.Tensor | None = None
        self._labels: torch.Tensor | None = None
        self._ptr = 0
        self._filled = 0

    def _init_bank(self, dim: int) -> None:
        self._bank = torch.zeros(self.size, dim, device=self.device)
        self._labels = torch.ones(self.size, dtype=torch.long, device=self.device)

    @property
    def is_ready(self) -> bool:
        return self._filled > 0

    def enqueue(self, embeddings: torch.Tensor) -> None:
        """Add L2-normalised embeddings (detached) to the queue."""
        embeddings = embeddings.detach().to(self.device)
        b, dim = embeddings.shape
        if b == 0:
            return
        if self._bank is None:
            self._init_bank(dim)
        for i in range(b):
            self._bank[self._ptr] = embeddings[i]
            self._ptr = (self._ptr + 1) % self.size
        self._filled = min(self._filled + b, self.size)

    def get(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return valid stored embeddings and their labels."""
        if self._bank is None or self._filled == 0:
            raise RuntimeError("Memory bank is empty.")
        if self._filled == self.size:
            return self._bank.clone(), self._labels.clone()
        return self._bank[: self._filled].clone(), self._labels[: self._filled].clone()

    def reset(self) -> None:
        self._bank = None
        self._labels = None
        self._ptr = 0
        self._filled = 0
