"""Binary focal loss for extreme rare/common class imbalance."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BinaryFocalLoss(nn.Module):
    """Binary focal loss.

    L = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Parameters
    ----------
    alpha : float – rare-class weight (alpha_f in the paper)
    gamma : float – focusing exponent (gamma_f in the paper)
    reduction : 'mean' | 'sum' | 'none'
    """

    def __init__(
        self,
        alpha: float = 0.75,
        gamma: float = 2.0,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        logits  : (N, 2) raw logits
        targets : (N,) LongTensor with values in {0, 1}
        """
        # Cross-entropy per sample
        ce = F.cross_entropy(logits, targets, reduction="none")
        p_t = torch.exp(-ce)  # probability of the true class

        # Per-sample alpha_t
        alpha_t = torch.where(targets == 1,
                              torch.full_like(ce, self.alpha),
                              torch.full_like(ce, 1.0 - self.alpha))

        loss = alpha_t * (1.0 - p_t) ** self.gamma * ce

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss
