"""Precompute TA-LA topology difficulty on the full reference graph.

Topology difficulty d_i is defined only for rare training nodes:

    T_same(i) = |{j in N_train(i) : y_j == y_i}| / (|N_train(i)| + eps)
    T_diff(i) = |{j in N_train(i) : y_j != y_i}| / (|N_train(i)| + eps)
    d_i = clip(log((T_diff(i) + eps) / (T_same(i) + eps)), 0, d_max)

Non-rare nodes receive d_i = 0.
Only train-labeled neighbors contribute to the statistics.
"""
from __future__ import annotations

import torch


def precompute_topology_difficulty(
    edge_index: torch.Tensor,
    labels: torch.Tensor,
    train_mask: torch.Tensor,
    rare_label: int = 1,
    eps: float = 1e-8,
    d_max: float = 2.0,
) -> torch.Tensor:
    """Compute per-node topology difficulty for the full graph.

    Parameters
    ----------
    edge_index : (2, E) LongTensor
    labels     : (N,) LongTensor – labels for ALL nodes (val/test values unused)
    train_mask : (N,) BoolTensor – True for training-labeled nodes
    rare_label : int – label value for rare cells (default 1)
    eps        : float – numerical stability constant
    d_max      : float – clip ceiling for difficulty score

    Returns
    -------
    difficulty : (N,) FloatTensor – d_i per node (0 for non-rare or unlabeled)
    """
    n = labels.shape[0]
    difficulty = torch.zeros(n, dtype=torch.float32)

    src, dst = edge_index[0], edge_index[1]

    # For each destination node i, collect source nodes j that are in train
    train_mask_src = train_mask[src]   # is j a training node?

    for i in range(n):
        if not (train_mask[i] and labels[i] == rare_label):
            continue

        # neighbors j of i that are training-labeled
        mask_i = (dst == i) & train_mask_src
        neighbor_labels = labels[src[mask_i]]

        n_neighbors = neighbor_labels.shape[0]
        if n_neighbors == 0:
            difficulty[i] = 0.0
            continue

        t_same = (neighbor_labels == rare_label).float().sum() / (n_neighbors + eps)
        t_diff = (neighbor_labels != rare_label).float().sum() / (n_neighbors + eps)
        d_i = torch.log(((t_diff + eps) / (t_same + eps)).clone().detach())
        difficulty[i] = d_i.clamp(0.0, d_max)

    return difficulty
