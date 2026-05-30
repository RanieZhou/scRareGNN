"""Topology-Aware Logit Adjustment (TA-LA) loss.

For rare training nodes, boost the rare-class logit by lambda_topo * d_i,
where d_i is precomputed topology difficulty from the full reference graph.
Loss is CE on adjusted logits. Non-rare nodes are unaffected.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TALALoss(nn.Module):
    """TA-LA training loss.

    Parameters
    ----------
    lambda_topo : float – strength of topology-aware logit boost
    rare_label  : int   – label index for rare class (default 1)
    reduction   : str   – 'mean' | 'sum' | 'none'
    """

    def __init__(
        self,
        lambda_topo: float = 0.5,
        rare_label: int = 1,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.lambda_topo = lambda_topo
        self.rare_label = rare_label
        self.reduction = reduction

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        difficulty: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        logits     : (N, 2) raw logits
        targets    : (N,) LongTensor
        difficulty : (N,) FloatTensor – precomputed d_i per node
        """
        adjusted = logits.clone()
        rare_mask = targets == self.rare_label
        # Boost rare logit for rare nodes proportionally to topology difficulty
        adjusted[rare_mask, self.rare_label] = (
            logits[rare_mask, self.rare_label]
            + self.lambda_topo * difficulty[rare_mask].to(logits.device)
        )
        loss = F.cross_entropy(adjusted, targets, reduction=self.reduction)
        return loss
