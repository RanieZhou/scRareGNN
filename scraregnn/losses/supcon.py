"""Supervised Contrastive Loss with optional memory bank support.

For each anchor i in the batch:
    L_i = -1/|P(i)| * sum_{p in P(i)} log [
        exp(q_i . q_p / tau) /
        sum_{a in A(i)} exp(q_i . q_a / tau)
    ]

P(i)  = same-class samples (batch positives + bank positives)
A(i)  = all other samples in batch + memory bank (excluding i itself)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SupervisedContrastiveLoss(nn.Module):
    """Supervised contrastive loss (Khosla et al. 2020).

    Parameters
    ----------
    temperature : float
    reduction   : 'mean' | 'sum' | 'none'
    """

    def __init__(self, temperature: float = 0.07, reduction: str = "mean") -> None:
        super().__init__()
        self.temperature = temperature
        self.reduction = reduction

    def forward(
        self,
        embeddings: torch.Tensor,
        labels: torch.Tensor,
        bank_embeddings: torch.Tensor | None = None,
        bank_labels: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        embeddings      : (N, D) L2-normalised projection embeddings from current batch
        labels          : (N,) LongTensor
        bank_embeddings : (M, D) L2-normalised embeddings from memory bank (detached)
        bank_labels     : (M,) LongTensor
        """
        device = embeddings.device
        n = embeddings.shape[0]

        # Build full key set: batch + bank
        if bank_embeddings is not None and bank_labels is not None and len(bank_labels) > 0:
            all_keys = torch.cat([embeddings, bank_embeddings.to(device)], dim=0)
            all_labels = torch.cat([labels, bank_labels.to(device)], dim=0)
        else:
            all_keys = embeddings
            all_labels = labels

        # Similarity matrix: (N, N + M)
        sim = torch.mm(embeddings, all_keys.t()) / self.temperature

        # Mask: exclude self (first N columns are batch, anchor i maps to column i)
        self_mask = torch.zeros(n, all_keys.shape[0], dtype=torch.bool, device=device)
        self_mask[:, :n] = torch.eye(n, dtype=torch.bool, device=device)

        # Positive mask: same class, excluding self
        pos_mask = (labels.unsqueeze(1) == all_labels.unsqueeze(0)).to(device)
        pos_mask = pos_mask & ~self_mask

        # Numerically stable log-sum-exp over all keys except self
        sim_masked = sim.clone()
        sim_masked[self_mask] = float("-inf")
        log_denom = torch.logsumexp(sim_masked, dim=1)  # (N,)

        # Per-anchor loss
        log_num = sim - log_denom.unsqueeze(1)  # (N, N+M)

        # Only average over positives; anchors with no positives get loss 0
        n_pos = pos_mask.float().sum(dim=1)          # (N,)
        has_pos = n_pos > 0

        loss_per_anchor = -(log_num * pos_mask.float()).sum(dim=1) / (n_pos + 1e-8)
        loss_per_anchor = loss_per_anchor * has_pos.float()

        if self.reduction == "mean":
            # Average only over anchors that have at least one positive
            return loss_per_anchor[has_pos].mean() if has_pos.any() else loss_per_anchor.mean()
        elif self.reduction == "sum":
            return loss_per_anchor.sum()
        return loss_per_anchor
