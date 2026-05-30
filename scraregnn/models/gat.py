"""Residual multi-head Graph Attention Network (pure PyTorch, no torch_geometric).

Each layer computes:
    h^(l) = LayerNorm(h^(l-1) + P_l * GAT^(l)(h^(l-1), E))

where P_l projects the concatenated multi-head output back to the residual dim.

Attention coefficient for edge (j -> i):
    e_ij = LeakyReLU(a^T [W h_i || W h_j])
    alpha_ij = softmax over j in N(i) of e_ij
    h_i' = ELU( sum_j alpha_ij * W h_j )   (per head)
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class GATLayer(nn.Module):
    """Single multi-head GAT layer.

    Parameters
    ----------
    in_dim   : input feature dimension
    out_dim  : per-head output dimension
    n_heads  : number of attention heads
    dropout  : dropout on attention weights
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        n_heads: int = 4,
        dropout: float = 0.2,
        leaky_negative_slope: float = 0.2,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.out_dim = out_dim
        self.dropout = dropout

        self.W = nn.Linear(in_dim, n_heads * out_dim, bias=False)
        # Attention vector: 2 * out_dim per head
        self.a = nn.Parameter(torch.empty(n_heads, 2 * out_dim))
        self.leaky = nn.LeakyReLU(leaky_negative_slope)
        self.attn_drop = nn.Dropout(dropout)
        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.xavier_uniform_(self.W.weight, gain=math.sqrt(2.0))
        nn.init.xavier_uniform_(self.a.unsqueeze(0))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x          : (N, in_dim)
        edge_index : (2, E) – [src_j, dst_i] pairs

        Returns
        -------
        out : (N, n_heads * out_dim)
        """
        n = x.shape[0]
        src, dst = edge_index[0], edge_index[1]

        # Linear transform: (N, H, D)
        Wx = self.W(x).view(n, self.n_heads, self.out_dim)

        # Gather source and destination features for each edge
        Wx_src = Wx[src]   # (E, H, D)
        Wx_dst = Wx[dst]   # (E, H, D)

        # Attention logits: (E, H)
        e = self.leaky((torch.cat([Wx_dst, Wx_src], dim=-1) * self.a).sum(dim=-1))

        # Softmax over incoming edges per destination node (MPS-compatible)
        # Subtract per-node max for numerical stability via a two-pass approach:
        # pass 1: clamp e to avoid extreme exp values (avoids scatter_reduce_ amax)
        e_shifted = e - e.detach().max()          # global shift, stable enough
        exp_e = torch.exp(e_shifted)              # (E, H)

        # Compute normalisation denominator per (dst, head)
        denom = torch.zeros(n, self.n_heads, device=x.device)
        denom.scatter_add_(0, dst.unsqueeze(1).expand_as(exp_e), exp_e)
        alpha = exp_e / (denom[dst] + 1e-16)     # (E, H)

        alpha = self.attn_drop(alpha)

        # Aggregate: (N, H, D)
        agg = torch.zeros(n, self.n_heads, self.out_dim, device=x.device)
        weighted = alpha.unsqueeze(-1) * Wx_src  # (E, H, D)
        agg.scatter_add_(0, dst.unsqueeze(1).unsqueeze(2).expand_as(weighted), weighted)

        out = F.elu(agg)                         # (N, H, D)
        return out.reshape(n, self.n_heads * self.out_dim)


class ResidualGAT(nn.Module):
    """Two-layer residual GAT with LayerNorm.

    Parameters
    ----------
    in_dim     : input feature dimension (= scVI latent dim)
    hidden_dim : per-head hidden dimension
    n_heads    : number of attention heads per layer
    n_layers   : number of GAT layers (default 2)
    dropout    : attention dropout
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList()
        self.projections = nn.ModuleList()
        self.norms = nn.ModuleList()

        curr_dim = in_dim
        for _ in range(n_layers):
            self.layers.append(GATLayer(curr_dim, hidden_dim, n_heads, dropout))
            gat_out = n_heads * hidden_dim
            # Project GAT output back to curr_dim so residual dimensions match
            self.projections.append(nn.Linear(gat_out, curr_dim, bias=False))
            self.norms.append(nn.LayerNorm(curr_dim))

        self.out_dim = curr_dim

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x          : (N, in_dim)
        edge_index : (2, E)

        Returns
        -------
        z' : (N, in_dim)
        """
        h = x
        for gat_layer, proj, norm in zip(self.layers, self.projections, self.norms):
            h_new = proj(gat_layer(h, edge_index))
            h = norm(h + h_new)
        return h
