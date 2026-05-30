"""CLI: precompute TA-LA topology difficulty from the full reference graph.

Topology difficulty d_i is computed on the full training graph using
train-labeled neighbors only.  The result is saved as a (N,) float tensor.

Usage:
    python scripts/precompute_topology.py \
        --graph data/graphs/baron_k15_cosine.pt \
        --labels data/processed/baron_labels.npy \
        --train-mask data/splits/baron_train_mask.npy \
        --out data/graphs/baron_topology_difficulty.pt \
        --rare-label 1 --d-max 2.0
"""
import argparse
from pathlib import Path
import numpy as np
import torch

from scraregnn.graph.topology import precompute_topology_difficulty


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Precompute TA-LA topology difficulty on full reference graph."
    )
    p.add_argument("--graph", required=True, help="Path to .pt graph file (edge_index)")
    p.add_argument("--labels", required=True, help="Path to .npy label array (N,)")
    p.add_argument("--train-mask", required=True,
                   help="Path to .npy boolean mask for training nodes (N,)")
    p.add_argument("--out", required=True, help="Output .pt path")
    p.add_argument("--rare-label", type=int, default=1)
    p.add_argument("--d-max", type=float, default=2.0)
    p.add_argument("--eps", type=float, default=1e-8)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    graph_data = torch.load(args.graph, map_location="cpu")
    edge_index = graph_data["edge_index"]

    labels = torch.from_numpy(np.load(args.labels)).long()
    train_mask = torch.from_numpy(np.load(args.train_mask)).bool()

    print(f"Graph: {labels.shape[0]} nodes, {edge_index.shape[1]} edges")
    print(f"Train nodes: {train_mask.sum().item()} | "
          f"Rare train: {(labels[train_mask] == args.rare_label).sum().item()}")

    difficulty = precompute_topology_difficulty(
        edge_index=edge_index,
        labels=labels,
        train_mask=train_mask,
        rare_label=args.rare_label,
        eps=args.eps,
        d_max=args.d_max,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(difficulty, out_path)
    print(f"Saved difficulty tensor {difficulty.shape} to {out_path}")
    rare_diff = difficulty[labels == args.rare_label]
    print(f"Rare cell difficulty | mean={rare_diff.mean():.4f} "
          f"max={rare_diff.max():.4f}")


if __name__ == "__main__":
    main()
