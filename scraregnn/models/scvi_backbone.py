"""scVI pretraining and frozen-encoder wrapper."""
from __future__ import annotations

from pathlib import Path
import anndata as ad
import numpy as np
import torch


def _scvi_accelerator() -> str:
    """Return the accelerator string scvi-tools understands."""
    if torch.cuda.is_available():
        return "gpu"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class ScVIBackbone:
    """Wrapper around scvi-tools SCVI for two-stage scRareGNN.

    Usage
    -----
    backbone = ScVIBackbone(n_latent=20)
    backbone.train(adata_ref, layer="counts", batch_key=None,
                   max_epochs=100, batch_size=128)
    z = backbone.encode(adata)   # np.ndarray (N, n_latent)
    backbone.save("outputs/checkpoints/scvi")
    """

    def __init__(self, n_latent: int = 20) -> None:
        self.n_latent = n_latent
        self._model = None

    def train(
        self,
        adata: ad.AnnData,
        layer: str | None = None,
        batch_key: str | None = None,
        max_epochs: int = 100,
        batch_size: int = 128,
        early_stopping: bool = True,
        **kwargs,
    ) -> None:
        import scvi

        scvi.model.SCVI.setup_anndata(adata, layer=layer, batch_key=batch_key)
        self._model = scvi.model.SCVI(adata, n_latent=self.n_latent)

        accelerator = _scvi_accelerator()
        self._model.train(
            max_epochs=max_epochs,
            batch_size=batch_size,
            early_stopping=early_stopping,
            accelerator=accelerator,
            **kwargs,
        )

    def encode(self, adata: ad.AnnData) -> np.ndarray:
        """Return deterministic latent mean for each cell. Shape (N, n_latent)."""
        if self._model is None:
            raise RuntimeError("ScVIBackbone must be trained before encoding.")
        return self._model.get_latent_representation(adata)

    def save(self, dir_path: str | Path) -> None:
        dir_path = Path(dir_path)
        dir_path.mkdir(parents=True, exist_ok=True)
        self._model.save(str(dir_path), overwrite=True)

    def load(self, dir_path: str | Path, adata: ad.AnnData) -> None:
        import scvi

        self._model = scvi.model.SCVI.load(str(dir_path), adata=adata)
