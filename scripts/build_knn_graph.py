"""CLI: build and save a kNN graph from precomputed scVI embeddings.

Usage:
    python scripts/build_knn_graph.py \
        --embeddings data/processed/baron_scvi_z.npy \
        --out data/graphs/baron_k15_cosine.pt \
        --k 15 --metric cosine
"""
import argparse
from pathlib import Path
import numpy as np
import torch

from scraregnn.graph.knn import build_knn_graph


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build kNN graph from scVI embeddings.")
    p.add_argument("--embeddings", required=True, help="Path to .npy embedding file")
    p.add_argument("--out", required=True, help="Output .pt path for edge_index")
    p.add_argument("--k", type=int, default=15)
    p.add_argument("--metric", default="cosine", choices=["cosine", "euclidean"])
    p.add_argument("--no-symmetrize", action="store_true")
    p.add_argument("--no-self-loops", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    z = np.load(args.embeddings)
    print(f"Loaded embeddings: {z.shape}")

    edge_index, n_nodes = build_knn_graph(
        z,
        k=args.k,
        metric=args.metric,
        symmetrize=not args.no_symmetrize,
        add_self_loops=not args.no_self_loops,
    )
    print(f"Graph: {n_nodes} nodes, {edge_index.shape[1]} edges")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"edge_index": edge_index, "n_nodes": n_nodes,
                "k": args.k, "metric": args.metric}, out_path)
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
