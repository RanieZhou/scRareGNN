"""k-NN graph construction in scVI latent space."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors


def build_knn_graph(
    z: np.ndarray | torch.Tensor,
    k: int = 15,
    metric: str = "cosine",
    symmetrize: bool = True,
    add_self_loops: bool = True,
    n_jobs: int = -1,
) -> tuple[torch.Tensor, int]:
    """Build a kNN graph from latent embeddings.

    Returns
    -------
    edge_index : LongTensor of shape (2, E)
        Source and destination node indices.
    n_nodes : int
    """
    if isinstance(z, torch.Tensor):
        z = z.detach().cpu().numpy()

    n = z.shape[0]
    nn = NearestNeighbors(n_neighbors=k + 1, metric=metric, algorithm="auto",
                          n_jobs=n_jobs)
    nn.fit(z)
    # distances unused; indices include self as first neighbor
    _, indices = nn.kneighbors(z)
    # indices shape: (n, k+1); first column is self
    src = np.repeat(np.arange(n), k)
    dst = indices[:, 1:].ravel()   # drop self-neighbor column

    if symmetrize:
        src_sym = np.concatenate([src, dst])
        dst_sym = np.concatenate([dst, src])
        # deduplicate
        edges = np.unique(np.stack([src_sym, dst_sym], axis=1), axis=0)
        src, dst = edges[:, 0], edges[:, 1]

    if add_self_loops:
        self_idx = np.arange(n)
        src = np.concatenate([src, self_idx])
        dst = np.concatenate([dst, self_idx])
        # deduplicate again after adding self-loops
        edges = np.unique(np.stack([src, dst], axis=1), axis=0)
        src, dst = edges[:, 0], edges[:, 1]

    edge_index = torch.from_numpy(np.stack([src, dst], axis=0)).long()
    return edge_index, n
