"""Full scRareGNN model: frozen scVI → residual GAT → cls/proj heads."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from scraregnn.models.gat import ResidualGAT


class ScRareGNN(nn.Module):
    """Two-stage scRareGNN GNN module (scVI backbone is external).

    Parameters
    ----------
    in_dim      : dimension of scVI latent embeddings (n_latent)
    hidden_dim  : per-head dimension inside GAT layers
    n_heads     : attention heads per layer
    n_layers    : number of GAT layers
    proj_dim    : contrastive projection head output dimension
    n_classes   : number of output classes (2 for rare/common)
    dropout     : GAT attention dropout
    """

    def __init__(
        self,
        in_dim: int = 20,
        hidden_dim: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        proj_dim: int = 128,
        n_classes: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.gnn = ResidualGAT(
            in_dim=in_dim,
            hidden_dim=hidden_dim,
            n_heads=n_heads,
            n_layers=n_layers,
            dropout=dropout,
        )
        gnn_out = self.gnn.out_dim  # same as in_dim after residual projection

        # Classification head
        self.cls_head = nn.Sequential(
            nn.Linear(gnn_out, gnn_out // 2),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(gnn_out // 2, n_classes),
        )

        # Projection head for contrastive learning
        self.proj_head = nn.Sequential(
            nn.Linear(gnn_out, gnn_out),
            nn.ELU(),
            nn.Linear(gnn_out, proj_dim),
        )

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        x          : (N, in_dim) scVI latent embeddings
        edge_index : (2, E) graph

        Returns
        -------
        z_refined  : (N, in_dim) GNN-refined embeddings
        logits     : (N, n_classes) classification logits
        proj       : (N, proj_dim) L2-normalised contrastive embeddings
        """
        z = self.gnn(x, edge_index)
        logits = self.cls_head(z)
        proj = F.normalize(self.proj_head(z), dim=-1)
        return z, logits, proj

    @torch.no_grad()
    def predict_proba(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
    ) -> torch.Tensor:
        """Return softmax rare-cell probability. Shape (N,)."""
        self.eval()
        _, logits, _ = self.forward(x, edge_index)
        return F.softmax(logits, dim=-1)[:, 1]
