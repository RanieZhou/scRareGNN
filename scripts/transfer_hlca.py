"""Cross-dataset transfer benchmark for scRareGNN on the two HLCA lung datasets.

Both HLCA datasets (Nawijn 2021, Seibold 2020) share the SAME 27402 Ensembl
gene space and the SAME `ann_finest_level` annotation, and both contain the rare
airway-epithelial types Ionocyte and Tuft. This lets us evaluate the real design
goal of scRareGNN: train on one dataset's rare cells, then *detect the same rare
type in a different, unseen dataset* -- exactly sc-SynO's native use case.

Protocol (joint-scVI + batch_key, the user-selected strategy)
-------------------------------------------------------------
1. Concatenate Nawijn + Seibold on the shared genes; tag each cell with `source`.
2. Train ONE scVI with `batch_key="source"` (study-level batch correction) so both
   datasets land in a shared, batch-corrected latent. scVI is unsupervised and
   never sees the rare-cell labels -> the transfer boundary stays clean.
3. Build ONE joint kNN graph over the COMBINED latent so cells from the two
   datasets become each other's neighbours -> *cross-dataset edges*. This is the
   fix for the collapse seen with the earlier block-diagonal (per-dataset)
   subgraph design: there, the GAT was trained on dataset A's graph and applied to
   B's *disjoint* graph with no shared anchors, so the learned message-passing
   never generalised (transfer AUPRC ~0.01 while a plain LR on the same latent hit
   ~0.97). A single graph lets attention/aggregation bridge the two datasets.
4. For each (rare_type, A->B) task this is now a *transductive* node-classification
   problem: the GAT does message-passing over the FULL graph (A+B), but the loss is
   computed only on A's labelled train nodes (B stays unlabelled). The threshold is
   picked on A's val split; predictions are then read off B's nodes and scored
   against B's labels. The full graph (~92k nodes) needs a GPU with enough memory
   (server-class); local MPS will OOM.

Mirrored by scripts/transfer_scsyno.py for a head-to-head comparison.

Usage:
    python scripts/transfer_hlca.py [--seed 42] [--device auto] [--force-retrain-scvi]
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
import torch
import yaml
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors

from scraregnn.models.scvi_backbone import ScVIBackbone
from scraregnn.models.scraregnn import ScRareGNN
from scraregnn.training.trainer import Trainer
from scraregnn.graph.knn import build_knn_graph
from scraregnn.graph.topology import precompute_topology_difficulty
from scraregnn.evaluation.thresholding import select_threshold
from scraregnn.evaluation.metrics import compute_metrics
from scraregnn.utils.seed import set_seed, get_device
from scraregnn.utils.logging import get_logger

warnings.filterwarnings("ignore")
logger = get_logger(__name__)

NAWIJN = "data/raw/HLCA/nawijn_2021.h5ad"
SEIBOLD = "data/raw/HLCA/seibold_2020_10xv3.h5ad"
CELL_TYPE_COL = "ann_finest_level"
COUNTS_LAYER = "counts"

# (rare_type, train_source, test_source)
TRANSFER_TASKS = [
    ("Ionocyte", "nawijn", "seibold"),
    ("Ionocyte", "seibold", "nawijn"),
    ("Tuft", "seibold", "nawijn"),
    ("Tuft", "nawijn", "seibold"),
]


def _ensure_counts(adata: ad.AnnData) -> ad.AnnData:
    if COUNTS_LAYER not in adata.layers:
        if adata.raw is not None:
            adata.layers[COUNTS_LAYER] = adata.raw.X
        else:
            raise ValueError("No counts layer and adata.raw is None")
    return adata


def load_combined():
    a = _ensure_counts(ad.read_h5ad(NAWIJN))
    b = _ensure_counts(ad.read_h5ad(SEIBOLD))
    a = ad.AnnData(X=a.X, obs=a.obs[[CELL_TYPE_COL]].copy(), var=a.var.copy(),
                   layers={COUNTS_LAYER: a.layers[COUNTS_LAYER]})
    b = ad.AnnData(X=b.X, obs=b.obs[[CELL_TYPE_COL]].copy(), var=b.var.copy(),
                   layers={COUNTS_LAYER: b.layers[COUNTS_LAYER]})
    combined = ad.concat([a, b], join="inner", label="source",
                         keys=["nawijn", "seibold"], index_unique="-")
    combined.obs["source"] = combined.obs["source"].astype("category")
    logger.info(f"Combined: {combined.shape} | "
                f"nawijn={int((combined.obs['source']=='nawijn').sum())} "
                f"seibold={int((combined.obs['source']=='seibold').sum())} | "
                f"shared genes={combined.n_vars}")
    return combined


def build_cross_knn_graph(z, source, k, k_cross, metric, symmetrize,
                          add_self_loops, sources=("nawijn", "seibold")):
    """Joint kNN graph + forced cross-dataset edges (mutual-kNN).

    The plain joint kNN graph over the batch-corrected latent yields very few
    cross-dataset edges (~1.7% here) because the two studies still occupy mostly
    separate regions (batch-mixing AUROC ~0.92). With so few bridges, a GAT
    trained on the small dataset cannot propagate signal into the large one, so
    train-on-small -> test-on-large transfer collapses (AUROC ~0.54).

    Fix: on top of the global kNN, connect every cell to its `k_cross` nearest
    neighbours *in the other dataset*. This guarantees each test-dataset node has
    a path to the train-dataset region regardless of the global batch separation.
    Returns (edge_index, n_nodes).
    """
    base_ei, n = build_knn_graph(z, k=k, metric=metric, symmetrize=symmetrize,
                                 add_self_loops=add_self_loops)
    if k_cross <= 0:
        return base_ei, n

    source = np.asarray(source)
    groups = {s: np.where(source == s)[0] for s in sources}
    src_parts = [base_ei[0].numpy()]
    dst_parts = [base_ei[1].numpy()]
    a, b = sources
    for q_name, t_name in [(a, b), (b, a)]:
        q_idx, t_idx = groups[q_name], groups[t_name]
        kk = min(k_cross, len(t_idx))
        nn = NearestNeighbors(n_neighbors=kk, metric=metric, n_jobs=-1).fit(z[t_idx])
        _, nbr = nn.kneighbors(z[q_idx])          # local indices into t_idx
        s = np.repeat(q_idx, kk)
        d = t_idx[nbr.ravel()]
        # add both directions so the cross edges are symmetric
        src_parts += [s, d]
        dst_parts += [d, s]

    src = np.concatenate(src_parts)
    dst = np.concatenate(dst_parts)
    edges = np.unique(np.stack([src, dst], axis=1), axis=0)
    return torch.from_numpy(edges.T).long(), n


def build_trainer(model, tcfg, device):
    return Trainer(
        model=model, device=device,
        alpha=tcfg["alpha"], beta=tcfg["beta"], gamma=tcfg["gamma"],
        focal_alpha=tcfg["focal_alpha"], focal_gamma=tcfg["focal_gamma"],
        lambda_topo=tcfg["lambda_topo"], supcon_temp=tcfg["supcon_temp"],
        supcon_batch=tcfg.get("supcon_batch", 256),
        supcon_min_rare=tcfg.get("supcon_min_rare", 32),
        supcon_min_cells=tcfg.get("supcon_min_cells", 50),
        bank_size=tcfg["bank_size"], warmup_epochs=tcfg["warmup_epochs"],
        min_epochs=tcfg.get("min_epochs", 10), lr=tcfg["lr"],
        weight_decay=tcfg["weight_decay"], patience=tcfg["patience"],
        max_grad_norm=tcfg.get("max_grad_norm", 0.0), max_epochs=tcfg["max_epochs"],
    )


def _empty_cache(device):
    if device == "mps":
        torch.mps.empty_cache()
    elif device == "cuda":
        torch.cuda.empty_cache()


def transfer_one(task, z, labels, a_idx, b_idx, full_graph,
                 cfg, device, seed, ckpt_dir):
    """Transductive transfer on ONE joint graph.

    Message-passing runs over the full A+B graph; loss is computed only on A's
    labelled train nodes; predictions are read off B's nodes.
    """
    mcfg, tcfg = cfg["model"], cfg["training"]
    n_total = z.shape[0]

    # ---- A's train/val split, expressed as masks over the FULL graph ------ #
    yA = labels[a_idx]
    tr_local, val_local = train_test_split(
        np.arange(len(a_idx)), test_size=0.15, stratify=yA, random_state=seed)
    train_mask = np.zeros(n_total, dtype=bool); train_mask[a_idx[tr_local]] = True
    val_mask = np.zeros(n_total, dtype=bool);   val_mask[a_idx[val_local]] = True
    logger.info(f"  [A] n={len(a_idx)} train={int(train_mask.sum())} "
                f"(rare={int(labels[train_mask].sum())}) val={int(val_mask.sum())} "
                f"(rare={int(labels[val_mask].sum())}) | B(test) n={len(b_idx)} "
                f"(rare={int(labels[b_idx].sum())})")

    x = torch.from_numpy(z).float()
    labels_t = torch.from_numpy(labels).long()
    train_mask_t = torch.from_numpy(train_mask)
    val_mask_t = torch.from_numpy(val_mask)
    # topology difficulty uses ONLY train-node labels, propagated over the graph
    difficulty = precompute_topology_difficulty(
        full_graph, labels_t, train_mask_t,
        d_max=cfg["topology"]["d_max"], eps=cfg["topology"]["eps"])

    model = ScRareGNN(in_dim=z.shape[1], hidden_dim=mcfg["hidden_dim"],
                      n_heads=mcfg["n_heads"], n_layers=mcfg["n_layers"],
                      proj_dim=mcfg["proj_dim"], n_classes=mcfg["n_classes"],
                      dropout=mcfg["dropout"])
    trainer = build_trainer(model, tcfg, device)
    ckpt = Path(ckpt_dir) / f"{task}_best.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    result = trainer.train(x=x, edge_index=full_graph, labels=labels_t,
                           train_mask=train_mask_t, val_mask=val_mask_t,
                           difficulty=difficulty, max_epochs=tcfg["max_epochs"],
                           checkpoint_path=str(ckpt))
    # trainer restores best weights into `model`
    model.eval()

    # ---- one full-graph forward; slice val (threshold) and B (test) ------- #
    x_dev, ei_dev = x.to(device), full_graph.to(device)
    with torch.no_grad():
        proba_all = model.predict_proba(x_dev, ei_dev).cpu().numpy()
    del x_dev, ei_dev
    _empty_cache(device)

    threshold = select_threshold(labels[val_mask], proba_all[val_mask],
                                 criterion=cfg["evaluation"]["threshold_criterion"])
    m = compute_metrics(labels[b_idx], proba_all[b_idx], threshold=threshold,
                        fdr=cfg["evaluation"]["fdr"])
    m["threshold"] = threshold
    m["best_val_auprc"] = result["best_val_auprc"]
    return m


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    p.add_argument("--force-retrain-scvi", action="store_true")
    p.add_argument("--k-cross", type=int, default=15,
                   help="forced nearest-neighbour edges INTO the other dataset "
                        "(mutual-kNN). 0 = plain joint kNN (no forced bridges).")
    args = p.parse_args()

    device = get_device(args.device)
    set_seed(args.seed)
    logger.info(f"Device: {device}")

    with open(_PROJECT_ROOT / "experiments/hlca_nawijn_phase1/config.yaml") as f:
        base_cfg = yaml.safe_load(f)
    gcfg = base_cfg["graph"]

    combined = load_combined()
    source = combined.obs["source"].values

    # ---- 1. joint scVI with study-level batch correction (cached) -------- #
    scvi_dir = Path("outputs/checkpoints/hlca_transfer/scvi")
    backbone = ScVIBackbone(n_latent=base_cfg["scvi"]["n_latent"])
    if scvi_dir.exists() and not args.force_retrain_scvi:
        logger.info(f"Loading cached joint scVI from {scvi_dir}")
        backbone.load(scvi_dir, combined)
    else:
        logger.info("Training joint scVI (batch_key='source') ...")
        backbone.train(combined, layer=COUNTS_LAYER, batch_key="source",
                       max_epochs=base_cfg["scvi"]["max_epochs"],
                       batch_size=base_cfg["scvi"]["batch_size"],
                       early_stopping=base_cfg["scvi"]["early_stopping"])
        backbone.save(scvi_dir)
    z = backbone.encode(combined)
    logger.info(f"Joint latent: {z.shape}")

    # free scVI's MPS/GPU allocations so the full GAT memory budget is available
    import gc
    del backbone
    combined.layers.clear()  # counts no longer needed; keep obs/var for labels
    gc.collect()
    _empty_cache(device)

    # ---- 2. ONE joint kNN graph + forced cross-dataset edges ------------- #
    # cross-dataset edges let the GAT bridge nawijn <-> seibold (see docstring)
    src_idx = {s: np.where(source == s)[0] for s in ["nawijn", "seibold"]}
    full_graph, _ = build_cross_knn_graph(
        z, source, k=gcfg["k"], k_cross=args.k_cross, metric=gcfg["metric"],
        symmetrize=gcfg["symmetrize"], add_self_loops=gcfg["add_self_loops"])
    # report how many edges actually cross the dataset boundary
    src_code = (source == "seibold").astype(np.int64)
    e = full_graph.numpy()
    cross = int((src_code[e[0]] != src_code[e[1]]).sum())
    logger.info(f"  joint graph: nodes={z.shape[0]} edges={full_graph.shape[1]} "
                f"cross-dataset edges={cross} ({100*cross/full_graph.shape[1]:.1f}%)")

    out_dir = Path("outputs/metrics/transfer_hlca")
    out_dir.mkdir(parents=True, exist_ok=True)
    all_results = {}

    # ---- 3. transfer tasks ----------------------------------------------- #
    for rare_type, a_src, b_src in TRANSFER_TASKS:
        task = f"{rare_type}_{a_src}2{b_src}"
        logger.info(f"\n{'='*64}\n  TRANSFER: {task}\n{'='*64}")
        labels = (combined.obs[CELL_TYPE_COL] == rare_type).astype(int).values
        m = transfer_one(task, z, labels, src_idx[a_src], src_idx[b_src],
                         full_graph, base_cfg, device,
                         args.seed, "outputs/checkpoints/hlca_transfer")
        m.update({"rare_type": rare_type, "train_source": a_src, "test_source": b_src})
        all_results[task] = m
        logger.info(f"  {task}: F1={m['f1']:.3f} P={m['precision']:.3f} "
                    f"R={m['recall']:.3f} AUPRC={m['auprc']:.3f}")

    out_path = out_dir / "transfer_metrics.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)

    logger.info(f"\n{'='*64}\n  scRareGNN cross-dataset transfer summary\n{'='*64}")
    logger.info(f"  {'task':<26}{'F1':>8}{'Prec':>8}{'Recall':>8}{'AUPRC':>8}")
    for task, m in all_results.items():
        logger.info(f"  {task:<26}{m['f1']:>8.3f}{m['precision']:>8.3f}"
                    f"{m['recall']:>8.3f}{m['auprc']:>8.3f}")
    logger.info(f"  -> {out_path}")


if __name__ == "__main__":
    main()
