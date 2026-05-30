"""Stage 2 training for baron_intra_phase1.

Called from run.py after scVI pretraining and graph/topology construction.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import torch
import yaml

from scraregnn.models.scraregnn import ScRareGNN
from scraregnn.training.trainer import Trainer
from scraregnn.evaluation.thresholding import select_threshold
from scraregnn.evaluation.metrics import compute_metrics
from scraregnn.utils.logging import get_logger

logger = get_logger(__name__)


def train_gnn(
    z: np.ndarray,
    labels: np.ndarray,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    test_mask: np.ndarray,
    edge_index: torch.Tensor,
    difficulty: torch.Tensor,
    cfg: dict,
    device: str = "cpu",
) -> dict:
    """Train GNN and return metrics dict."""
    mcfg = cfg["model"]
    tcfg = cfg["training"]
    ocfg = cfg["outputs"]

    model = ScRareGNN(
        in_dim=z.shape[1],
        hidden_dim=mcfg["hidden_dim"],
        n_heads=mcfg["n_heads"],
        n_layers=mcfg["n_layers"],
        proj_dim=mcfg["proj_dim"],
        n_classes=mcfg["n_classes"],
        dropout=mcfg["dropout"],
    )

    trainer = Trainer(
        model=model,
        device=device,
        alpha=tcfg["alpha"],
        beta=tcfg["beta"],
        gamma=tcfg["gamma"],
        focal_alpha=tcfg["focal_alpha"],
        focal_gamma=tcfg["focal_gamma"],
        lambda_topo=tcfg["lambda_topo"],
        supcon_temp=tcfg["supcon_temp"],
        supcon_batch=tcfg.get("supcon_batch", 256),
        supcon_min_rare=tcfg.get("supcon_min_rare", 32),
        supcon_min_cells=tcfg.get("supcon_min_cells", 50),
        bank_size=tcfg["bank_size"],
        warmup_epochs=tcfg["warmup_epochs"],
        min_epochs=tcfg.get("min_epochs", 10),
        lr=tcfg["lr"],
        weight_decay=tcfg["weight_decay"],
        patience=tcfg["patience"],
        max_grad_norm=tcfg.get("max_grad_norm", 0.0),
        max_epochs=tcfg["max_epochs"],
    )

    checkpoint_path = Path(ocfg["checkpoint_dir"]) / "best_model.pt"

    x = torch.from_numpy(z).float()
    y = torch.from_numpy(labels).long()
    t_mask = torch.from_numpy(train_mask)
    v_mask = torch.from_numpy(val_mask)

    result = trainer.train(
        x=x,
        edge_index=edge_index,
        labels=y,
        train_mask=t_mask,
        val_mask=v_mask,
        difficulty=difficulty,
        max_epochs=tcfg["max_epochs"],
        checkpoint_path=str(checkpoint_path),
    )
    logger.info(f"Training complete. Best val AUPRC: {result['best_val_auprc']:.4f}")

    # Select threshold on validation set
    model.eval()
    x_dev = x.to(device)
    ei_dev = edge_index.to(device)
    with torch.no_grad():
        val_proba = model.predict_proba(x_dev, ei_dev)[v_mask].cpu().numpy()
    val_labels = labels[val_mask]
    threshold = select_threshold(val_labels, val_proba,
                                 criterion=cfg["evaluation"]["threshold_criterion"])
    logger.info(f"Selected threshold: {threshold:.4f}")

    # Final test metrics (query once, no further tuning)
    te_mask = torch.from_numpy(test_mask)
    with torch.no_grad():
        test_proba = model.predict_proba(x_dev, ei_dev)[te_mask].cpu().numpy()
    test_labels = labels[test_mask]
    metrics = compute_metrics(test_labels, test_proba, threshold=threshold,
                              fdr=cfg["evaluation"]["fdr"])
    metrics["threshold"] = threshold
    metrics["best_val_auprc"] = result["best_val_auprc"]

    metrics_dir = Path(ocfg["metrics_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    with open(metrics_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    logger.info("Test metrics:")
    for k, v in metrics.items():
        logger.info(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    return metrics
