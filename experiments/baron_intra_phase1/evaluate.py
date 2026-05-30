"""Standalone evaluation script: load saved model and report metrics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from scraregnn.models.scraregnn import ScRareGNN
from scraregnn.models.scvi_backbone import ScVIBackbone
from scraregnn.graph.knn import build_knn_graph
from scraregnn.evaluation.metrics import compute_metrics
from scraregnn.evaluation.calibration import (
    TemperatureScaler, expected_calibration_error, brier_score
)
from scraregnn.utils.io import load_checkpoint
from scraregnn.utils.logging import get_logger

logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--threshold", type=float, default=None,
                   help="Override threshold; otherwise use value in metrics.json")
    p.add_argument("--device", default="cpu")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    # Load metrics for threshold
    metrics_path = Path(cfg["outputs"]["metrics_dir"]) / "metrics.json"
    threshold = args.threshold
    if threshold is None and metrics_path.exists():
        with open(metrics_path) as f:
            saved = json.load(f)
        threshold = saved.get("threshold", 0.5)
    threshold = threshold or 0.5

    # Load checkpoint and reconstruct model
    state = load_checkpoint(args.checkpoint, map_location=args.device)
    mcfg = cfg["model"]
    model = ScRareGNN(
        in_dim=cfg["scvi"]["n_latent"],
        hidden_dim=mcfg["hidden_dim"],
        n_heads=mcfg["n_heads"],
        n_layers=mcfg["n_layers"],
        proj_dim=mcfg["proj_dim"],
        n_classes=mcfg["n_classes"],
        dropout=mcfg["dropout"],
    )
    model.load_state_dict(state["model_state"])
    model.eval()

    logger.info(f"Model loaded from {args.checkpoint}")
    logger.info(f"Using threshold: {threshold:.4f}")
    logger.info("Run evaluate.py with a query adata to get cross-dataset metrics.")


if __name__ == "__main__":
    main()
