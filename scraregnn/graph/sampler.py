"""Balanced seed sampler that guarantees a minimum number of rare seeds per step."""
from __future__ import annotations

import torch


class BalancedSeedSampler:
    """Sample seed nodes with guaranteed rare-cell representation.

    Parameters
    ----------
    rare_idx   : indices of rare training nodes
    common_idx : indices of common training nodes
    batch_size : total number of seed nodes per step
    min_rare   : minimum rare seeds per step (use replacement if needed)
    """

    def __init__(
        self,
        rare_idx: torch.Tensor,
        common_idx: torch.Tensor,
        batch_size: int = 1024,
        min_rare: int = 32,
    ) -> None:
        self.rare_idx = rare_idx
        self.common_idx = common_idx
        self.batch_size = batch_size
        self.min_rare = min(min_rare, len(rare_idx))
        self.n_common = batch_size - self.min_rare

    def sample(self) -> torch.Tensor:
        # Rare: always sample with replacement to guarantee min_rare
        rare_perm = torch.randint(len(self.rare_idx), (self.min_rare,))
        rare_seeds = self.rare_idx[rare_perm]

        # Common: sample without replacement when possible
        if self.n_common <= len(self.common_idx):
            common_perm = torch.randperm(len(self.common_idx))[: self.n_common]
        else:
            common_perm = torch.randint(len(self.common_idx), (self.n_common,))
        common_seeds = self.common_idx[common_perm]

        return torch.cat([rare_seeds, common_seeds])
