"""Diagnose WHY scRareGNN's cross-dataset transfer collapsed.

Loads the cached joint scVI (outputs/checkpoints/hlca_transfer/scvi), encodes the
combined HLCA atlas, and runs two cheap diagnostics on the 20-dim latent:

  (1) Plain classifier transfer (LR / kNN) train-on-A -> test-on-B for each task.
      Isolates "is the LATENT transferable?" from "is the GAT the problem?".
      If even LR fails on the latent, the bottleneck is the scVI representation,
      not the GNN.
  (2) Batch-mixing check: how separable are the two datasets in the latent?
      Train LR to predict source (nawijn vs seibold). AUROC ~0.5 => well mixed
      (good); ~1.0 => batch_key correction failed, datasets occupy different
      regions and nothing can transfer.

Threshold-free AUPRC/AUROC are the honest metrics here.

Usage:
    python scripts/diag_latent_transfer.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import average_precision_score, roc_auc_score

from scripts.transfer_hlca import load_combined, CELL_TYPE_COL, TRANSFER_TASKS
from scraregnn.models.scvi_backbone import ScVIBackbone
from scraregnn.utils.logging import get_logger

warnings.filterwarnings("ignore")
logger = get_logger(__name__)


def main() -> None:
    combined = load_combined()
    source = combined.obs["source"].values

    backbone = ScVIBackbone(n_latent=20)
    backbone.load("outputs/checkpoints/hlca_transfer/scvi", combined)
    z = backbone.encode(combined)
    logger.info(f"Latent: {z.shape}")

    # (2) batch-mixing: can a classifier tell the two datasets apart in latent? #
    src_bin = (source == "seibold").astype(int)
    proba = cross_val_predict(
        LogisticRegression(max_iter=2000, class_weight="balanced"),
        z, src_bin, cv=3, method="predict_proba")[:, 1]
    logger.info(f"\n[Batch-mixing] LR source-classification AUROC = "
                f"{roc_auc_score(src_bin, proba):.3f}  "
                f"(~0.5 = well mixed; ~1.0 = NOT corrected -> transfer impossible)")

    # (1) plain classifier transfer on the latent ------------------------- #
    logger.info(f"\n[Latent transfer] train-on-A -> test-on-B (threshold-free)")
    logger.info(f"  {'task':<26}{'clf':>5}{'AUPRC':>9}{'AUROC':>9}{'baseAUPRC':>11}")
    for rare_type, a_src, b_src in TRANSFER_TASKS:
        labels = (combined.obs[CELL_TYPE_COL] == rare_type).astype(int).values
        a_idx = np.where(source == a_src)[0]
        b_idx = np.where(source == b_src)[0]
        Xa, ya = z[a_idx], labels[a_idx]
        Xb, yb = z[b_idx], labels[b_idx]
        base = yb.mean()  # random-baseline AUPRC = positive prevalence
        if ya.sum() < 2:
            logger.info(f"  {rare_type+'_'+a_src+'2'+b_src:<26}  -- train rare<2, skip")
            continue
        for name, clf in [("lr", LogisticRegression(max_iter=2000, class_weight="balanced")),
                          ("knn", KNeighborsClassifier(n_neighbors=10))]:
            clf.fit(Xa, ya)
            sb = clf.predict_proba(Xb)[:, 1]
            ap = average_precision_score(yb, sb)
            au = roc_auc_score(yb, sb)
            logger.info(f"  {rare_type+'_'+a_src+'2'+b_src:<26}{name:>5}{ap:>9.3f}"
                        f"{au:>9.3f}{base:>11.4f}")


if __name__ == "__main__":
    main()
