"""Cross-dataset inference for scRareGNN.

Strict reference-only setting:
  1. Align query genes to reference feature space
  2. Encode query with frozen scVI encoder
  3. Build independent query kNN graph
  4. Run trained GNN + cls head
  5. Return rare-cell probabilities (no query labels used)
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
import anndata as ad

from scraregnn.models.scvi_backbone import ScVIBackbone
from scraregnn.models.scraregnn import ScRareGNN
from scraregnn.graph.knn import build_knn_graph
from scraregnn.utils.io import load_checkpoint


class Predictor:
    """Inference pipeline for a trained scRareGNN.

    Parameters
    ----------
    model         : trained ScRareGNN (in eval mode)
    backbone      : trained + frozen ScVIBackbone
    graph_params  : dict with kNN construction params (k, metric, etc.)
    device        : inference device
    """

    def __init__(
        self,
        model: ScRareGNN,
        backbone: ScVIBackbone,
        graph_params: dict | None = None,
        device: str = "cpu",
    ) -> None:
        self.model = model.to(device).eval()
        self.backbone = backbone
        self.graph_params = graph_params or {"k": 15, "metric": "cosine"}
        self.device = device

    @torch.no_grad()
    def predict(self, adata_query: ad.AnnData) -> np.ndarray:
        """Return rare-cell probability for each query cell. Shape (N,)."""
        z0 = self.backbone.encode(adata_query)          # (N, latent_dim)
        edge_index, _ = build_knn_graph(z0, **self.graph_params)

        x = torch.from_numpy(z0).float().to(self.device)
        edge_index = edge_index.to(self.device)

        proba = self.model.predict_proba(x, edge_index)
        return proba.cpu().numpy()

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        scvi_dir: str | Path,
        adata_ref: ad.AnnData,
        model_kwargs: dict | None = None,
        graph_params: dict | None = None,
        device: str = "cpu",
    ) -> "Predictor":
        """Load predictor from saved checkpoint and scVI directory."""
        backbone = ScVIBackbone()
        backbone.load(scvi_dir, adata_ref)

        state = load_checkpoint(checkpoint_path, map_location=device)
        model_kwargs = model_kwargs or {}
        model = ScRareGNN(**model_kwargs)
        model.load_state_dict(state["model_state"])
        model.eval()

        return cls(model=model, backbone=backbone,
                   graph_params=graph_params, device=device)
