"""Cross-dataset transfer: scVI-latent (+) sc-SynO markers FUSION vs baselines.

Motivation (from the diagnostics in this project)
--------------------------------------------------
On cross-dataset rare-cell transfer the two existing representations are
*complementary*, not strictly ordered:

  task            sc-SynO markers AUPRC   scVI-latent+LR AUPRC
  Ionocyte s->n         0.92                    0.87
  Tuft     s->n         0.38   <-- markers fail 0.58   <-- latent wins
  Tuft     n->s         0.90                    0.76
  Ionocyte n->s         0.99                    0.97

The batch-corrected scVI latent is transfer-robust where marker genes drift; the
marker genes carry sharp top-end discriminability where the 20-dim latent is
over-compressed. Fusing them should cover both failure modes and beat sc-SynO.

The GAT is deliberately dropped: the diagnostics showed it *loses* to a plain LR
on its own latent under dataset shift, and the full-graph version OOMs locally.
A fusion classifier is GAT-free, so it runs locally in seconds (scVI is cached).

Methods evaluated per (rare_type, A->B) task -- all train on A, score on B
--------------------------------------------------------------------------
  scsyno_top{20,50} : markers + LoRAS + LR(C=1e5)         <- faithful sc-SynO
  latent_lr         : z + LR(balanced)                    <- our simple baseline
  latent_loras_lr   : z + LoRAS + LR(balanced)
  fusion_top{20,50} : standardize([z | markers]) + LoRAS + LR(balanced)   <- OURS
  fusionlate_top{N} : 0.5*proba(sc-SynO markers) + 0.5*proba(latent_lr)   <- OURS

FAITHFULNESS: sc-SynO's pipeline (markers->LoRAS->LR C=1e5) is reproduced verbatim
from benchmark_scsyno.py; only the *input normalization* is the canonical
counts->LogNormalize (matching the sc-SynO notebooks), applied identically to
every method so the comparison is internally apples-to-apples.

Usage:
    python scripts/transfer_fusion.py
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
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import average_precision_score

from scripts.transfer_hlca import (
    load_combined, CELL_TYPE_COL, COUNTS_LAYER, TRANSFER_TASKS)
from scripts.benchmark_scsyno import top_markers, resample
from scraregnn.models.scvi_backbone import ScVIBackbone
from scraregnn.evaluation.metrics import compute_metrics
from scraregnn.evaluation.thresholding import select_threshold
from scraregnn.utils.logging import get_logger

warnings.filterwarnings("ignore")
logger = get_logger(__name__)

SCVI_DIR = "outputs/checkpoints/hlca_transfer/scvi"
N_LATENT = 20
N_MARKERS = [20, 50]
FDR = 0.05
SEED = 42


def _lr_balanced():
    return LogisticRegression(max_iter=2000, class_weight="balanced")


def _lr_scsyno():
    return LogisticRegression(C=1e5, solver="lbfgs", max_iter=2000)


def _densify(X):
    return np.asarray(X.todense()) if hasattr(X, "todense") else np.asarray(X)


def _fit_proba(clf, Xtr, ytr, Xte):
    clf.fit(Xtr, ytr)
    return clf.predict_proba(Xte)[:, 1]


def _rank01(x):
    """Percentile-rank to [0,1] -- neutralises classifier (mis)calibration."""
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return np.zeros_like(x)
    return (rankdata(x, method="average") - 1.0) / (len(x) - 1.0)


def adaptive_late_fusion(za, ya, zb, Ma, Mb, seed,
                         n_repeats=5, w_grid=None):
    """Rank-averaged late fusion; blend weight + threshold tuned ROBUSTLY on A.

    Two representations are blended by percentile rank: the sc-SynO marker model
    (LR C=1e5 on LoRAS-resampled markers) and the scVI-latent model (balanced LR).
    The blend weight ``w_marker`` and the decision threshold are both selected on
    source A only -- no target (B) leakage.

    Robustness (critical on ultra-rare tasks with <20 positives):
      * weight: averaged val-AUPRC over ``n_repeats`` stratified splits, with the
        FULL [0,1] grid so a useless latent can be dropped entirely (w->1.0) and a
        drifting marker set can be dropped (w->0.0). The repeat-averaging is what
        prevents the single-split collapse -- not an artificial clamp.
      * threshold: out-of-fold combined scores over ALL of A (StratifiedKFold), so
        every positive contributes; a single 30% split leaves only ~4 positives and
        makes the F1 threshold wildly unstable.
    Returns (proba_B in [0,1], threshold, chosen_w).
    """
    if w_grid is None:
        w_grid = np.linspace(0.0, 1.0, 11)
    n_pos = int(ya.sum())

    # ---- 1) choose blend weight by repeat-averaged validation AUPRC --------- #
    ap_by_w = np.zeros(len(w_grid))
    for r in range(n_repeats):
        tr, va = train_test_split(np.arange(len(ya)), test_size=0.3,
                                  stratify=ya, random_state=seed + r)
        Xr, yr = resample("loras", Ma[tr], ya[tr], seed + r)
        mlr = _lr_scsyno().fit(Xr, yr)
        zlr = _lr_balanced().fit(za[tr], ya[tr])
        rm_va = _rank01(mlr.predict_proba(Ma[va])[:, 1])
        rz_va = _rank01(zlr.predict_proba(za[va])[:, 1])
        for j, w in enumerate(w_grid):
            ap_by_w[j] += average_precision_score(
                ya[va], w * rm_va + (1.0 - w) * rz_va)
    best_w = float(w_grid[int(np.argmax(ap_by_w))])

    # ---- 2) stable threshold from out-of-fold combined scores over all A ---- #
    n_splits = int(min(5, max(2, n_pos)))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof_m = np.zeros(len(ya))
    oof_z = np.zeros(len(ya))
    for tri, vai in skf.split(np.arange(len(ya)), ya):
        Xr, yr = resample("loras", Ma[tri], ya[tri], seed)
        oof_m[vai] = _lr_scsyno().fit(Xr, yr).predict_proba(Ma[vai])[:, 1]
        oof_z[vai] = _lr_balanced().fit(za[tri], ya[tri]).predict_proba(za[vai])[:, 1]
    comb_oof = best_w * _rank01(oof_m) + (1.0 - best_w) * _rank01(oof_z)
    thr = select_threshold(ya, comb_oof, criterion="f1")

    # ---- 3) refit both models on ALL of A, score B -------------------------- #
    Xr, yr = resample("loras", Ma, ya, seed)
    mlr = _lr_scsyno().fit(Xr, yr)
    zlr = _lr_balanced().fit(za, ya)
    rm_b = _rank01(mlr.predict_proba(Mb)[:, 1])
    rz_b = _rank01(zlr.predict_proba(zb)[:, 1])
    return best_w * rm_b + (1.0 - best_w) * rz_b, thr, best_w


def make_lognorm(combined):
    """Canonical sc-SynO input: counts -> normalize_total(1e4) -> log1p."""
    ln = ad.AnnData(X=combined.layers[COUNTS_LAYER].copy(),
                    obs=combined.obs.copy(), var=combined.var.copy())
    sc.pp.normalize_total(ln, target_sum=1e4)
    sc.pp.log1p(ln)
    return ln


def eval_task(rare_type, a_src, b_src, z, ln, source):
    labels = (ln.obs[CELL_TYPE_COL] == rare_type).astype(int).values
    a = np.where(source == a_src)[0]
    b = np.where(source == b_src)[0]
    ya, yb = labels[a], labels[b]
    za, zb = z[a], z[b]
    logger.info(f"  train(A={a_src})={len(a)} (rare={int(ya.sum())}) "
                f"test(B={b_src})={len(b)} (rare={int(yb.sum())})")
    out = {}

    def record(name, proba, threshold=0.5):
        m = compute_metrics(yb, proba, threshold=threshold, fdr=FDR)
        out[name] = {k: m[k] for k in
                     ("auprc", "auroc", "f1", "precision", "recall",
                      f"recall_at_fdr{int(FDR*100)}")}
        logger.info(f"    {name:<20} AUPRC={m['auprc']:.3f}  AUROC={m['auroc']:.3f}"
                    f"  F1={m['f1']:.3f}")

    # ---- latent-only baselines ------------------------------------------- #
    record("latent_lr", _fit_proba(_lr_balanced(), za, ya, zb))
    Xr, yr = resample("loras", za, ya, SEED)
    record("latent_loras_lr", _fit_proba(_lr_balanced(), Xr, yr, zb))
    p_latent = _fit_proba(_lr_balanced(), za, ya, zb)  # reused for late fusion

    # ---- marker-based (sc-SynO) and fusions, per marker count ------------ #
    for n_top in N_MARKERS:
        markers = top_markers(ln, labels, a, n_top)
        M = _densify(ln[:, markers].X)
        Ma, Mb = M[a], M[b]

        # sc-SynO faithful: markers + LoRAS + LR(C=1e5)
        Xr, yr = resample("loras", Ma, ya, SEED)
        p_marker = _fit_proba(_lr_scsyno(), Xr, yr, Mb)
        record(f"scsyno_top{n_top}", p_marker)

        # fusion (early): standardize([z | markers]) + LoRAS + LR(balanced)
        Fa = np.hstack([za, Ma])
        Fb = np.hstack([zb, Mb])
        scaler = StandardScaler().fit(Fa)
        Fa_s, Fb_s = scaler.transform(Fa), scaler.transform(Fb)
        Xr, yr = resample("loras", Fa_s, ya, SEED)
        record(f"fusion_top{n_top}", _fit_proba(_lr_balanced(), Xr, yr, Fb_s))

        # fusion (late): average sc-SynO-marker proba with latent proba
        record(f"fusionlate_top{n_top}", 0.5 * (p_marker + p_latent))

        # fusion (rank, fixed 50/50): rank-average -> scale/calibration robust
        record(f"fusionrank_top{n_top}",
               0.5 * (_rank01(p_marker) + _rank01(p_latent)))

        # fusion (adaptive): rank-avg, blend weight tuned on A's val split
        p_adapt, thr_adapt, w_adapt = adaptive_late_fusion(
            za, ya, zb, Ma, Mb, SEED)
        record(f"fusionadapt_top{n_top}", p_adapt, threshold=thr_adapt)
        out[f"fusionadapt_top{n_top}"]["w_marker"] = float(w_adapt)
        logger.info(f"      (adapt w_marker={w_adapt:.1f})")

    out["_rare_type"] = rare_type
    out["_train_source"] = a_src
    out["_test_source"] = b_src
    return out


def main() -> None:
    combined = load_combined()
    source = np.asarray(combined.obs["source"].values)

    backbone = ScVIBackbone(n_latent=N_LATENT)
    backbone.load(SCVI_DIR, combined)
    z = backbone.encode(combined)
    logger.info(f"Latent: {z.shape}")

    ln = make_lognorm(combined)
    logger.info(f"Log-norm gene space: {ln.shape} (max={float(ln.X.max()):.2f})")

    all_results = {}
    for rare_type, a_src, b_src in TRANSFER_TASKS:
        task = f"{rare_type}_{a_src}2{b_src}"
        logger.info(f"\n{'='*64}\n  FUSION TRANSFER: {task}\n{'='*64}")
        all_results[task] = eval_task(rare_type, a_src, b_src, z, ln, source)

    out_dir = Path("outputs/metrics/transfer_fusion")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "transfer_metrics.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)

    # ---- head-to-head AUPRC table: our best fusion vs sc-SynO best -------- #
    logger.info(f"\n{'='*78}\n  AUPRC head-to-head (cross-dataset transfer)\n{'='*78}")
    logger.info(f"  {'task':<24}{'scSynO':>9}{'fus_l':>9}{'fus_rk':>9}"
                f"{'fus_ad':>9}{'winner':>10}")
    methods_scsyno = ["scsyno_top20", "scsyno_top50"]
    wins = {"scSynO": 0, "fusionL": 0, "fusionRk": 0, "fusionAd": 0}
    n_beat = {"fusionL": 0, "fusionRk": 0, "fusionAd": 0}
    for task, r in all_results.items():
        scsyno = max(r[m]["auprc"] for m in methods_scsyno)
        fus_l = max(r["fusionlate_top20"]["auprc"], r["fusionlate_top50"]["auprc"])
        fus_rk = max(r["fusionrank_top20"]["auprc"], r["fusionrank_top50"]["auprc"])
        fus_ad = max(r["fusionadapt_top20"]["auprc"], r["fusionadapt_top50"]["auprc"])
        best_name = max([("scSynO", scsyno), ("fusionL", fus_l),
                         ("fusionRk", fus_rk), ("fusionAd", fus_ad)],
                        key=lambda t: t[1])[0]
        wins[best_name] += 1
        for nm, v in [("fusionL", fus_l), ("fusionRk", fus_rk), ("fusionAd", fus_ad)]:
            if v >= scsyno:
                n_beat[nm] += 1
        logger.info(f"  {task:<24}{scsyno:>9.3f}{fus_l:>9.3f}{fus_rk:>9.3f}"
                    f"{fus_ad:>9.3f}{best_name:>10}")
    logger.info(f"  overall winner counts: {wins}")
    logger.info(f"  tasks where fusion >= sc-SynO (out of {len(all_results)}): {n_beat}")
    logger.info(f"  -> {out_path}")


if __name__ == "__main__":
    main()
