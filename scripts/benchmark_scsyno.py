"""Benchmark sc-SynO faithfully against scRareGNN on the same datasets.

This runs sc-SynO's OWN pipeline end-to-end -- it does NOT substitute scVI
features. sc-SynO (Schmidt et al. 2021, baseline/sc-SynO) is:

    log-normalized gene expression
      -> top-N marker genes for the rare type (N in {20, 50}, as in the paper)
      -> oversample the minority class (none / SMOTE / ADASYN / LoRAS)
      -> classify with Logistic Regression / Linear SVM / KNN

The LoRAS routine and the LR/SVM/KNN settings are reproduced verbatim from the
repo's CV notebooks (baseline/sc-SynO/*/CV_*.ipynb). Only the *benchmark
harness* is shared with scRareGNN: the same datasets, the same rare-cell target,
and the SAME 5-fold StratifiedKFold test splits (shuffle=True, random_state=seed)
so that F1 is directly comparable to the scRareGNN CV numbers. Marker genes are
selected on each fold's TRAINING cells only (no test leakage).

Usage:
    python scripts/benchmark_scsyno.py \
        --config experiments/hlca_seibold_phase1/config.yaml \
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
from sklearn import preprocessing
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors, KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from scraregnn.evaluation.metrics import compute_metrics
from scraregnn.utils.logging import get_logger

warnings.filterwarnings("ignore")
logger = get_logger(__name__)

N_MARKERS = [20, 50]  # sc-SynO reports top-20 and top-50 marker-gene feature sets


# --------------------------------------------------------------------------- #
# LoRAS oversampling -- reproduced from baseline/sc-SynO CV notebooks
# --------------------------------------------------------------------------- #
def _neighbour_groups(data: np.ndarray, n_neb: int) -> np.ndarray:
    nbrs = NearestNeighbors(n_neighbors=n_neb, algorithm="ball_tree").fit(data)
    _, indices = nbrs.kneighbors(data)
    return np.asarray(indices)


def loras_oversample(min_pts: np.ndarray, n_target: int, rng: np.random.Generator,
                     n_neb: int = 3, shadow: int = 100, sigma: float = 0.005,
                     num_afcomb: int | None = None) -> np.ndarray:
    """Localized Random Affine Shadowsampling. Returns `n_target` synthetic points."""
    n_min, n_feat = min_pts.shape
    n_neb = min(n_neb, n_min)
    num_afcomb = num_afcomb or n_feat
    nb_list = _neighbour_groups(min_pts, n_neb)
    per_parent = max(1, int(np.ceil(n_target / n_min)))
    generated = []
    for i in range(n_min):
        group = min_pts[nb_list[i]]
        shadows = np.repeat(group, shadow, axis=0)
        shadows = shadows + rng.normal(0.0, sigma, size=shadows.shape)
        n_shadow = shadows.shape[0]
        for _ in range(per_parent):
            idx = rng.integers(n_shadow, size=num_afcomb)
            w = rng.integers(1, 100, size=num_afcomb).astype(float)
            aff_w = w / w.sum()
            generated.append(aff_w @ shadows[idx, :])
    generated = np.asarray(generated)
    if len(generated) > n_target:
        generated = generated[rng.permutation(len(generated))[:n_target]]
    return generated


def resample(method: str, X: np.ndarray, y: np.ndarray, seed: int):
    n_min, n_maj = int(y.sum()), int((y == 0).sum())
    if method == "none" or n_min == 0:
        return X, y
    if method == "loras":
        rng = np.random.default_rng(seed)
        synth = loras_oversample(X[y == 1], max(0, n_maj - n_min), rng)
        if len(synth) == 0:
            return X, y
        return (np.concatenate([X, synth]),
                np.concatenate([y, np.ones(len(synth))]))
    k = min(5, n_min - 1)
    if k < 1:
        return X, y
    try:
        if method == "smote":
            from imblearn.over_sampling import SMOTE
            return SMOTE(random_state=seed, k_neighbors=k).fit_resample(X, y)
        if method == "adasyn":
            from imblearn.over_sampling import ADASYN
            return ADASYN(random_state=seed, n_neighbors=k).fit_resample(X, y)
    except (ValueError, RuntimeError) as e:
        logger.warning(f"  {method} failed ({e}); no oversampling")
    return X, y


# --------------------------------------------------------------------------- #
# Classifiers -- settings verbatim from sc-SynO notebooks
# --------------------------------------------------------------------------- #
def fit_score(clf_name: str, Xtr, ytr, Xte):
    """Return y_score on test (proba of class 1, or decision score) + threshold."""
    if clf_name == "lr":
        clf = LogisticRegression(C=1e5, solver="lbfgs", max_iter=2000)
        clf.fit(Xtr, ytr)
        return clf.predict_proba(Xte)[:, 1], 0.5
    if clf_name == "knn":
        clf = KNeighborsClassifier(n_neighbors=10)
        clf.fit(Xtr, ytr)
        return clf.predict_proba(Xte)[:, 1], 0.5
    if clf_name == "svm":
        # notebook scales train and test separately before LinearSVC
        Xtr_s = preprocessing.scale(Xtr)
        Xte_s = preprocessing.scale(Xte)
        clf = LinearSVC(random_state=0, tol=1e-5)
        clf.fit(Xtr_s, ytr)
        return clf.decision_function(Xte_s), 0.0
    raise ValueError(clf_name)


COMBOS = [
    ("none", "lr"), ("none", "svm"), ("none", "knn"),
    ("smote", "lr"), ("smote", "knn"),
    ("adasyn", "lr"),
    ("loras", "lr"), ("loras", "svm"), ("loras", "knn"),
]


# --------------------------------------------------------------------------- #
# Data: log-normalized gene expression (sc-SynO's native input)
# --------------------------------------------------------------------------- #
def load_lognorm(cfg: dict):
    adata = ad.read_h5ad(cfg["data"]["raw_path"])
    counts_layer = cfg["data"]["counts_layer"]
    if counts_layer != "X" and counts_layer in adata.layers:
        adata.X = adata.layers[counts_layer].copy()
    elif adata.raw is not None and float(adata.X.max()) < 50:  # X already log-norm
        adata.X = adata.raw.X.copy()
    # else: X is already counts
    # Seurat-style LogNormalize
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    labels = (adata.obs[cfg["data"]["cell_type_col"]]
              == cfg["data"]["rare_cell_type"]).astype(int).values
    logger.info(f"Gene-space features: {adata.shape} | rare={int(labels.sum())} "
                f"({labels.mean()*100:.2f}%)")
    return adata, labels


def top_markers(adata, labels, train_idx, n_top: int):
    """Top-N marker genes for the rare group, computed on TRAINING cells only."""
    sub = adata[train_idx].copy()
    sub.obs["grp"] = np.where(labels[train_idx] == 1, "rare", "ref")
    sc.tl.rank_genes_groups(sub, "grp", groups=["rare"], reference="ref",
                            method="wilcoxon", n_genes=n_top)
    names = sub.uns["rank_genes_groups"]["names"]["rare"][:n_top]
    return list(names)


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

    adata, labels = load_lognorm(cfg)
    n = len(labels)
    var_index = list(adata.var_names)
    skf = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)

    # results keyed by "n_markers:oversample+clf"
    results: dict[str, list] = {}

    for fold_i, (train_idx, test_idx) in enumerate(skf.split(np.arange(n), labels)):
        ytr, yte = labels[train_idx], labels[test_idx]
        logger.info(f"Fold {fold_i+1}/{args.n_folds}: train={len(ytr)} "
                    f"(rare={int(ytr.sum())}) test={len(yte)} (rare={int(yte.sum())})")
        for n_top in N_MARKERS:
            markers = top_markers(adata, labels, train_idx, n_top)
            cols = [var_index.index(g) for g in markers]
            Xfull = adata[:, markers].X
            Xfull = np.asarray(Xfull.todense()) if hasattr(Xfull, "todense") else np.asarray(Xfull)
            Xtr, Xte = Xfull[train_idx], Xfull[test_idx]
            for ov, clf_name in COMBOS:
                Xr, yr = resample(ov, Xtr, ytr, args.seed + fold_i)
                try:
                    score, thr = fit_score(clf_name, Xr, yr, Xte)
                except Exception as e:
                    logger.warning(f"  top{n_top} {ov}+{clf_name} failed: {e}")
                    continue
                m = compute_metrics(yte, score, threshold=thr, fdr=fdr)
                m["fold"] = fold_i
                results.setdefault(f"top{n_top}:{ov}+{clf_name}", []).append(m)

    # aggregate
    metric_keys = ["f1", "precision", "recall", "auprc", "auroc", fdr_key]
    summary = {}
    for combo, folds in results.items():
        agg = {"per_fold": folds}
        for k in metric_keys:
            vals = [fm[k] for fm in folds]
            agg[f"{k}_mean"] = float(np.mean(vals))
            agg[f"{k}_std"] = float(np.std(vals))
        summary[combo] = agg

    best = max(summary, key=lambda c: summary[c]["f1_mean"])
    summary["_best_combo"] = best
    summary["_dataset"] = args.name
    summary["_n_folds"] = args.n_folds

    out_dir = Path("outputs/metrics/scsyno_benchmark")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.name}.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"\n{'='*70}\n  sc-SynO (gene-space) benchmark: {args.name}\n{'='*70}")
    logger.info(f"  {'combo':<22}{'F1':>16}{'Prec':>8}{'Recall':>8}{'AUPRC':>8}")
    for combo in [c for c in summary if not c.startswith("_")]:
        s = summary[combo]
        logger.info(f"  {combo:<22}{s['f1_mean']:.3f}+/-{s['f1_std']:.3f}   "
                    f"{s['precision_mean']:>6.3f}  {s['recall_mean']:>6.3f}  "
                    f"{s['auprc_mean']:>6.3f}")
    logger.info(f"  BEST: {best}  F1={summary[best]['f1_mean']:.3f}"
                f"+/-{summary[best]['f1_std']:.3f}  ->  {out_path}")


if __name__ == "__main__":
    main()
