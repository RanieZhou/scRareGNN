"""Cross-dataset transfer benchmark for sc-SynO (LoRAS) on the two HLCA datasets.

Mirrors scripts/transfer_hlca.py EXACTLY at the protocol level so sc-SynO and
scRareGNN are head-to-head comparable on cross-dataset transfer:

    train on ALL of source A's cells  ->  detect the rare type in source B.

sc-SynO's native pipeline is reproduced faithfully (see benchmark_scsyno.py):
    log-normalized gene expression
      -> top-N marker genes for the rare type (selected on source A only)
      -> oversample minority (none / LoRAS)
      -> Logistic Regression / KNN
Marker genes are picked on the TRAIN dataset only (no target leakage). Both HLCA
datasets share the identical 27402-gene Ensembl space, so A's markers index
directly into B.

Usage:
    python scripts/transfer_scsyno.py
"""
from __future__ import annotations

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

from scripts.benchmark_scsyno import top_markers, resample, fit_score
from scraregnn.evaluation.metrics import compute_metrics
from scraregnn.utils.logging import get_logger

warnings.filterwarnings("ignore")
logger = get_logger(__name__)

NAWIJN = "data/raw/HLCA/nawijn_2021.h5ad"
SEIBOLD = "data/raw/HLCA/seibold_2020_10xv3.h5ad"
CELL_TYPE_COL = "ann_finest_level"
N_MARKERS = [20, 50]
FDR = 0.05
SEED = 42

# (rare_type, train_source, test_source) -- identical to transfer_hlca.py
TRANSFER_TASKS = [
    ("Ionocyte", "nawijn", "seibold"),
    ("Ionocyte", "seibold", "nawijn"),
    ("Tuft", "seibold", "nawijn"),
    ("Tuft", "nawijn", "seibold"),
]
# sc-SynO core = LoRAS; report none baseline + LoRAS, with LR/KNN (SVM collapses)
COMBOS = [("none", "lr"), ("loras", "lr"), ("loras", "knn")]


def load_combined_lognorm():
    a = ad.read_h5ad(NAWIJN)
    b = ad.read_h5ad(SEIBOLD)
    a = ad.AnnData(X=a.X, obs=a.obs[[CELL_TYPE_COL]].copy(), var=a.var.copy())
    b = ad.AnnData(X=b.X, obs=b.obs[[CELL_TYPE_COL]].copy(), var=b.var.copy())
    adata = ad.concat([a, b], join="inner", label="source",
                      keys=["nawijn", "seibold"], index_unique="-")
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    logger.info(f"Combined log-norm: {adata.shape} | genes={adata.n_vars}")
    return adata


def main() -> None:
    adata = load_combined_lognorm()
    src = adata.obs["source"].values
    var_index = list(adata.var_names)
    out_dir = Path("outputs/metrics/transfer_scsyno")
    out_dir.mkdir(parents=True, exist_ok=True)
    all_results = {}

    for rare_type, a_src, b_src in TRANSFER_TASKS:
        task = f"{rare_type}_{a_src}2{b_src}"
        logger.info(f"\n{'='*64}\n  sc-SynO TRANSFER: {task}\n{'='*64}")
        labels = (adata.obs[CELL_TYPE_COL] == rare_type).astype(int).values
        a_idx = np.where(src == a_src)[0]
        b_idx = np.where(src == b_src)[0]
        logger.info(f"  train(A={a_src})={len(a_idx)} (rare={int(labels[a_idx].sum())}) "
                    f"test(B={b_src})={len(b_idx)} (rare={int(labels[b_idx].sum())})")

        task_res = {}
        for n_top in N_MARKERS:
            markers = top_markers(adata, labels, a_idx, n_top)
            Xfull = adata[:, markers].X
            Xfull = np.asarray(Xfull.todense()) if hasattr(Xfull, "todense") else np.asarray(Xfull)
            Xtr, Xte = Xfull[a_idx], Xfull[b_idx]
            ytr, yte = labels[a_idx], labels[b_idx]
            for ov, clf in COMBOS:
                Xr, yr = resample(ov, Xtr, ytr, SEED)
                try:
                    score, thr = fit_score(clf, Xr, yr, Xte)
                except Exception as e:
                    logger.warning(f"  top{n_top} {ov}+{clf} failed: {e}")
                    continue
                m = compute_metrics(yte, score, threshold=thr, fdr=FDR)
                key = f"top{n_top}:{ov}+{clf}"
                task_res[key] = m
                logger.info(f"  {key:<22} F1={m['f1']:.3f}  P={m['precision']:.3f}  "
                            f"R={m['recall']:.3f}  AUPRC={m['auprc']:.3f}")
        task_res["_rare_type"] = rare_type
        task_res["_train_source"] = a_src
        task_res["_test_source"] = b_src
        all_results[task] = task_res

    out_path = out_dir / "transfer_metrics.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    logger.info(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
