"""End-to-end run script for immune_asdc_phase1.

Supports two modes:
  --cv        : 5-fold stratified CV on reference (reliable model selection)
  (default)   : single train/val/test split

Usage:
    python experiments/immune_asdc_phase1/run.py \
        --config experiments/immune_asdc_phase1/config.yaml \
        --seed 42 [--cv] [--device auto|cpu|mps|cuda]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import anndata as ad
import numpy as np
import torch
import yaml
from sklearn.model_selection import StratifiedKFold, train_test_split

from scraregnn.models.scvi_backbone import ScVIBackbone
from scraregnn.graph.knn import build_knn_graph
from scraregnn.graph.topology import precompute_topology_difficulty
from scraregnn.utils.seed import set_seed, get_device
from scraregnn.utils.logging import get_logger


def _load_train_gnn():
    train_path = Path(__file__).parent / "train.py"
    spec = importlib.util.spec_from_file_location("immune_train", train_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.train_gnn


logger = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run immune_asdc_phase1 experiment.")
    p.add_argument("--config", default="experiments/immune_asdc_phase1/config.yaml")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    p.add_argument("--cv", action="store_true",
                   help="Use 5-fold stratified CV instead of single split")
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--force-retrain-scvi", action="store_true")
    p.add_argument("--force-rebuild-graph", action="store_true")
    return p.parse_args()


def encode_labels(adata: ad.AnnData, cell_type_col: str, rare_cell_type: str) -> np.ndarray:
    return (adata.obs[cell_type_col] == rare_cell_type).astype(int).values


def stratified_split(labels, train_frac, val_frac, seed):
    n = len(labels)
    idx = np.arange(n)
    test_frac = 1.0 - train_frac - val_frac
    train_idx, temp_idx = train_test_split(
        idx, test_size=(val_frac + test_frac), stratify=labels, random_state=seed)
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=test_frac / (val_frac + test_frac),
        stratify=labels[temp_idx], random_state=seed)
    masks = [np.zeros(n, dtype=bool) for _ in range(3)]
    masks[0][train_idx] = True
    masks[1][val_idx] = True
    masks[2][test_idx] = True
    return masks[0], masks[1], masks[2]


def _prepare_data_and_scvi(args, cfg):
    """Load data, train/load scVI, build graph."""
    data_path = cfg["data"]["raw_path"]
    logger.info(f"Loading data from {data_path}")
    adata = ad.read_h5ad(data_path)

    counts_layer = cfg["data"]["counts_layer"]

    # Handle datasets where raw counts are in adata.raw.X instead of layers
    if counts_layer not in adata.layers:
        if adata.raw is not None:
            logger.info("Extracting raw counts from adata.raw.X into layers['counts']")
            adata.layers[counts_layer] = adata.raw.X
        else:
            raise ValueError(
                f"Layer '{counts_layer}' not found and adata.raw is None.")

    scvi_layer = None if counts_layer == "X" else counts_layer

    labels = encode_labels(adata, cfg["data"]["cell_type_col"],
                           cfg["data"]["rare_cell_type"])
    logger.info(f"Cells: {len(labels)} | Rare: {labels.sum()} ({labels.mean()*100:.1f}%)")

    # scVI
    scvi_dir = Path(cfg["outputs"]["scvi_dir"])
    backbone = ScVIBackbone(n_latent=cfg["scvi"]["n_latent"])
    if scvi_dir.exists() and not args.force_retrain_scvi:
        logger.info(f"Loading cached scVI from {scvi_dir}")
        backbone.load(scvi_dir, adata)
    else:
        logger.info("Training scVI ...")
        backbone.train(adata, layer=scvi_layer,
                       batch_key=cfg["data"]["batch_key"],
                       max_epochs=cfg["scvi"]["max_epochs"],
                       batch_size=cfg["scvi"]["batch_size"],
                       early_stopping=cfg["scvi"]["early_stopping"])
        backbone.save(scvi_dir)

    z = backbone.encode(adata)
    logger.info(f"Encoded latent embeddings: {z.shape}")

    # kNN graph
    force_graph = args.force_rebuild_graph or args.force_retrain_scvi
    graph_cache = Path(cfg["outputs"]["graph_cache"])
    gcfg = cfg["graph"]
    if graph_cache.exists() and not force_graph:
        logger.info(f"Loading cached graph from {graph_cache}")
        edge_index = torch.load(graph_cache, map_location="cpu")["edge_index"]
    else:
        logger.info("Building kNN graph ...")
        edge_index, _ = build_knn_graph(
            z, k=gcfg["k"], metric=gcfg["metric"],
            symmetrize=gcfg["symmetrize"], add_self_loops=gcfg["add_self_loops"])
        graph_cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"edge_index": edge_index, "k": gcfg["k"],
                    "metric": gcfg["metric"]}, graph_cache)
    logger.info(f"Graph: edges={edge_index.shape[1]}")

    return adata, labels, z, edge_index


def run_single_split(args, cfg, labels, z, edge_index, device):
    """Original single train/val/test split mode."""
    train_gnn = _load_train_gnn()

    scfg = cfg["splits"]
    train_mask, val_mask, test_mask = stratified_split(
        labels, scfg["train_frac"], scfg["val_frac"], args.seed)
    logger.info(f"Split: train={train_mask.sum()} val={val_mask.sum()} test={test_mask.sum()}")

    # Topology difficulty
    force_graph = args.force_rebuild_graph or args.force_retrain_scvi
    topo_cache = Path(cfg["outputs"]["topology_cache"])
    if topo_cache.exists() and not force_graph:
        difficulty = torch.load(topo_cache, map_location="cpu")
    else:
        logger.info("Precomputing topology difficulty ...")
        difficulty = precompute_topology_difficulty(
            edge_index, torch.from_numpy(labels).long(),
            torch.from_numpy(train_mask),
            d_max=cfg["topology"]["d_max"], eps=cfg["topology"]["eps"])
        topo_cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(difficulty, topo_cache)

    Path(cfg["outputs"]["checkpoint_dir"]).mkdir(parents=True, exist_ok=True)
    Path(cfg["outputs"]["log_dir"]).mkdir(parents=True, exist_ok=True)

    metrics = train_gnn(z=z, labels=labels, train_mask=train_mask,
                        val_mask=val_mask, test_mask=test_mask,
                        edge_index=edge_index, difficulty=difficulty,
                        cfg=cfg, device=device)
    return metrics


def run_cv(args, cfg, labels, z, edge_index, device):
    """5-fold stratified CV."""
    train_gnn = _load_train_gnn()

    n_folds = args.n_folds
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=args.seed)
    n = len(labels)

    all_metrics: list[dict] = []

    for fold_i, (train_val_idx, test_idx) in enumerate(skf.split(np.arange(n), labels)):
        logger.info(f"\n{'='*60}")
        logger.info(f"  Fold {fold_i+1}/{n_folds}")
        logger.info(f"{'='*60}")

        train_idx, val_idx = train_test_split(
            train_val_idx, test_size=0.15,
            stratify=labels[train_val_idx], random_state=args.seed + fold_i)

        train_mask = np.zeros(n, dtype=bool)
        val_mask = np.zeros(n, dtype=bool)
        test_mask = np.zeros(n, dtype=bool)
        train_mask[train_idx] = True
        val_mask[val_idx] = True
        test_mask[test_idx] = True

        n_rare_train = labels[train_mask].sum()
        n_rare_val = labels[val_mask].sum()
        n_rare_test = labels[test_mask].sum()
        logger.info(
            f"  train={train_mask.sum()} (rare={n_rare_train}) | "
            f"val={val_mask.sum()} (rare={n_rare_val}) | "
            f"test={test_mask.sum()} (rare={n_rare_test})")

        difficulty = precompute_topology_difficulty(
            edge_index, torch.from_numpy(labels).long(),
            torch.from_numpy(train_mask),
            d_max=cfg["topology"]["d_max"], eps=cfg["topology"]["eps"])

        fold_cfg = dict(cfg)
        fold_outputs = {k: v for k, v in cfg["outputs"].items()}
        fold_outputs["checkpoint_dir"] = f"{cfg['outputs']['checkpoint_dir']}/fold{fold_i}"
        fold_outputs["metrics_dir"] = f"{cfg['outputs']['metrics_dir']}/fold{fold_i}"
        fold_cfg["outputs"] = fold_outputs

        Path(fold_outputs["checkpoint_dir"]).mkdir(parents=True, exist_ok=True)
        Path(fold_outputs["metrics_dir"]).mkdir(parents=True, exist_ok=True)

        metrics = train_gnn(z=z, labels=labels, train_mask=train_mask,
                            val_mask=val_mask, test_mask=test_mask,
                            edge_index=edge_index, difficulty=difficulty,
                            cfg=fold_cfg, device=device)
        metrics["fold"] = fold_i
        all_metrics.append(metrics)

    logger.info(f"\n{'='*60}")
    logger.info(f"  {n_folds}-Fold CV Summary")
    logger.info(f"{'='*60}")

    metric_keys = ["auprc", "auroc", "recall_at_fdr5", "f1", "precision", "recall"]
    summary = {}
    for k in metric_keys:
        vals = [m[k] for m in all_metrics if k in m]
        mean_v = np.mean(vals)
        std_v = np.std(vals)
        summary[f"{k}_mean"] = mean_v
        summary[f"{k}_std"] = std_v
        logger.info(f"  {k}: {mean_v:.4f} +/- {std_v:.4f}  ({vals})")

    summary["per_fold"] = all_metrics
    metrics_dir = Path(cfg["outputs"]["metrics_dir"])
    metrics_dir.mkdir(parents=True, exist_ok=True)
    with open(metrics_dir / "cv_metrics.json", "w") as f:
        json.dump(summary, f, indent=2)
    logger.info(f"CV metrics saved to {metrics_dir / 'cv_metrics.json'}")

    return summary


def main() -> None:
    args = parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = get_device(args.device)
    logger.info(f"Using device: {device}")
    set_seed(args.seed)

    adata, labels, z, edge_index = _prepare_data_and_scvi(args, cfg)

    if args.cv:
        result = run_cv(args, cfg, labels, z, edge_index, device)
    else:
        result = run_single_split(args, cfg, labels, z, edge_index, device)

    logger.info("=== Final results ===")
    for k, v in result.items():
        if isinstance(v, float):
            logger.info(f"  {k}: {v:.4f}")
        elif not isinstance(v, (list, dict)):
            logger.info(f"  {k}: {v}")


if __name__ == "__main__":
    main()
