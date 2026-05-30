"""Intra-dataset 5-fold CV for the scVI-latent (+) marker FUSION method.

Validates that the transfer-winning fusion (adaptive rank late-fusion of
sc-SynO markers + scVI latent) ALSO matches/beats sc-SynO on the SAME
intra-dataset 5-fold StratifiedKFold splits used by benchmark_scsyno.py
(shuffle=True, random_state=seed) -- so F1 is directly comparable.

Per fold (train -> test, same distribution):
  scsyno_top{20,50} : markers + LoRAS + LR(C=1e5)          (faithful sc-SynO)
  latent_lr         : scVI latent + LR(balanced)
  fusionadapt_top{N}: adaptive rank late-fusion (OURS); weight + threshold
                      tuned on an internal split of the TRAIN fold only.

Reuses the cached per-dataset scVI encoder (config outputs.scvi_dir). Marker
genes are selected on each fold's TRAIN cells only (no leakage).

Usage:
    python scripts/cv_fusion.py --config experiments/hlca_seibold_phase1/config.yaml \
        --name hlca_seibold_tuft [--n-folds 5] [--seed 42]
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import anndata as ad
import numpy as np
import scanpy as sc
import yaml
from sklearn.model_selection import StratifiedKFold

from scripts.benchmark_scsyno import top_markers, resample
from scripts.transfer_fusion import (
    _lr_balanced, _lr_scsyno, _densify, _fit_proba, adaptive_late_fusion)
from scraregnn.models.scvi_backbone import ScVIBackbone
from scraregnn.evaluation.metrics import compute_metrics
from scraregnn.utils.logging import get_logger

warnings.filterwarnings("ignore")
logger = get_logger(__name__)

N_MARKERS = [20, 50]


def load_for_fusion(cfg):
    """Return (adata_with_counts, lognorm_adata, labels). scVI uses counts;
    markers use canonical counts->LogNormalize."""
    raw_path = cfg["data"]["raw_path"]
    counts_layer = cfg["data"]["counts_layer"]
    cell_type_col = cfg["data"]["cell_type_col"]
    rare = cfg["data"]["rare_cell_type"]

    adata = ad.read_h5ad(raw_path)
    if counts_layer not in adata.layers:
        if adata.raw is not None:
            adata.layers[counts_layer] = adata.raw.X
        else:
            raise ValueError(f"No '{counts_layer}' layer and raw is None in {raw_path}")
    labels = (adata.obs[cell_type_col] == rare).astype(int).values

    ln = ad.AnnData(X=adata.layers[counts_layer].copy(),
                    obs=adata.obs.copy(), var=adata.var.copy())
    sc.pp.normalize_total(ln, target_sum=1e4)
    sc.pp.log1p(ln)
    logger.info(f"{raw_path}: {adata.shape} rare={int(labels.sum())} "
                f"({labels.mean()*100:.2f}%)  lognorm max={float(ln.X.max()):.2f}")
    return adata, ln, labels


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    fdr = cfg["evaluation"]["fdr"]
    fdr_key = f"recall_at_fdr{int(fdr*100)}"
    scvi_dir = cfg["outputs"]["scvi_dir"]

    adata, ln, labels = load_for_fusion(cfg)

    backbone = ScVIBackbone(n_latent=cfg["scvi"]["n_latent"])
    backbone.load(scvi_dir, adata)
    z = backbone.encode(adata)
    logger.info(f"Latent: {z.shape} (cached scVI from {scvi_dir})")

    n = len(labels)
    skf = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
    results: dict[str, list] = {}

    def add(name, fold, yte, proba, threshold):
        m = compute_metrics(yte, proba, threshold=threshold, fdr=fdr)
        results.setdefault(name, []).append(m)

    for fold_i, (tr, te) in enumerate(skf.split(np.arange(n), labels)):
        ytr, yte = labels[tr], labels[te]
        ztr, zte = z[tr], z[te]
        logger.info(f"Fold {fold_i+1}/{args.n_folds}: train={len(tr)} "
                    f"(rare={int(ytr.sum())}) test={len(te)} (rare={int(yte.sum())})")
        seed_f = args.seed + fold_i

        # latent-only LR (balanced); proba threshold 0.5
        add("latent_lr", fold_i, yte, _fit_proba(_lr_balanced(), ztr, ytr, zte), 0.5)

        for n_top in N_MARKERS:
            markers = top_markers(ln, labels, tr, n_top)
            M = _densify(ln[:, markers].X)
            Mtr, Mte = M[tr], M[te]

            # sc-SynO faithful: markers + LoRAS + LR(C=1e5)
            Xr, yr = resample("loras", Mtr, ytr, seed_f)
            add(f"scsyno_top{n_top}", fold_i, yte,
                _fit_proba(_lr_scsyno(), Xr, yr, Mte), 0.5)

            # OURS: adaptive rank late-fusion (weight + threshold from train only)
            p_ad, thr_ad, _ = adaptive_late_fusion(ztr, ytr, zte, Mtr, Mte, seed_f)
            add(f"fusionadapt_top{n_top}", fold_i, yte, p_ad, thr_ad)

    # aggregate
    keys = ["f1", "precision", "recall", "auprc", "auroc", fdr_key]
    summary = {}
    for name, folds in results.items():
        agg = {}
        for k in keys:
            vals = [fm[k] for fm in folds]
            agg[f"{k}_mean"] = float(np.mean(vals))
            agg[f"{k}_std"] = float(np.std(vals))
        summary[name] = agg
    summary["_dataset"] = args.name
    summary["_n_folds"] = args.n_folds

    out_dir = Path("outputs/metrics/cv_fusion")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.name}.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"\n{'='*72}\n  CV fusion: {args.name}\n{'='*72}")
    logger.info(f"  {'method':<20}{'F1':>16}{'AUPRC':>9}{'AUROC':>9}")
    order = ["scsyno_top20", "scsyno_top50", "latent_lr",
             "fusionadapt_top20", "fusionadapt_top50"]
    for name in [m for m in order if m in summary]:
        s = summary[name]
        logger.info(f"  {name:<20}{s['f1_mean']:.3f}+/-{s['f1_std']:.3f}    "
                    f"{s['auprc_mean']:>6.3f}   {s['auroc_mean']:>6.3f}")
    sc_best = max(summary["scsyno_top20"]["f1_mean"], summary["scsyno_top50"]["f1_mean"])
    fus_best = max(summary["fusionadapt_top20"]["f1_mean"],
                   summary["fusionadapt_top50"]["f1_mean"])
    verdict = "FUSION WINS" if fus_best > sc_best else "sc-SynO wins"
    logger.info(f"  best F1: sc-SynO={sc_best:.3f}  fusion={fus_best:.3f}  -> {verdict}")
    logger.info(f"  -> {out_path}")


if __name__ == "__main__":
    main()
