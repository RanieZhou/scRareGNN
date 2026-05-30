"""Split per-study datasets out of the full HLCA core atlas (lung.h5ad).

`lung.h5ad` is the HLCA core atlas (584,944 cells x 27,402 genes) that bundles 14
datasets in `obs['dataset']`. The scRareGNN experiments use two of them as
separate files. This script reproduces those files exactly.

Structure reproduced (matches the existing nawijn_2021.h5ad / seibold_*.h5ad):
  - subset lung by obs['dataset'] == <value>
  - X            : log-normalized expression (as in lung.h5ad)        [kept]
  - raw.X        : integer counts (as in lung.h5ad)                   [kept]
  - layers['counts'] : integer counts, copied from raw.X             [ADDED]
  - var          : the 6 HLCA var columns                            [kept]
The added `counts` layer is what the experiment configs read
(`data.counts_layer: counts`).

Usage:
    python scripts/split_hlca_datasets.py \
        --lung data/raw/HLCA/lung.h5ad \
        --out-dir data/raw/HLCA
"""
from __future__ import annotations

import argparse
from pathlib import Path

import anndata as ad

# dataset value in lung.obs['dataset']  ->  output filename
SPLITS = {
    "Nawijn_2021": "nawijn_2021.h5ad",
    "Seibold_2020_10Xv3": "seibold_2020_10xv3.h5ad",
}
DATASET_COL = "dataset"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--lung", default="data/raw/HLCA/lung.h5ad",
                   help="Path to the full HLCA atlas lung.h5ad")
    p.add_argument("--out-dir", default="data/raw/HLCA",
                   help="Directory to write the split .h5ad files")
    p.add_argument("--backed", action="store_true",
                   help="Open lung.h5ad in backed mode (lower peak RAM, slower). "
                        "Omit if the server has enough memory to load it fully.")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Reading {args.lung} (backed={args.backed}) ...")
    lung = ad.read_h5ad(args.lung, backed="r" if args.backed else None)
    print(f"  atlas: {lung.shape}")
    if DATASET_COL not in lung.obs.columns:
        raise KeyError(f"obs column '{DATASET_COL}' not found in {args.lung}")

    avail = set(lung.obs[DATASET_COL].astype(str).unique())
    for value, fname in SPLITS.items():
        if value not in avail:
            raise ValueError(
                f"dataset value '{value}' not present in obs['{DATASET_COL}']. "
                f"Available: {sorted(avail)}")

        mask = (lung.obs[DATASET_COL].astype(str) == value).values
        sub = lung[mask]
        # materialize (needed for backed mode and to edit layers)
        sub = sub.to_memory() if args.backed else sub.copy()

        if sub.raw is None:
            raise ValueError(f"{value}: lung.raw is None; cannot build counts layer.")
        # raw holds the integer counts on the SAME 27402-gene space as X
        sub.layers["counts"] = sub.raw.X.copy()

        # drop now-unused obs categories so the file is clean
        for col in sub.obs.select_dtypes("category").columns:
            sub.obs[col] = sub.obs[col].cat.remove_unused_categories()

        out_path = out_dir / fname
        print(f"  {value:24s} -> {out_path}  shape={sub.shape} "
              f"layers={list(sub.layers.keys())} raw={'yes' if sub.raw is not None else 'no'}")
        sub.write_h5ad(out_path)

    print("Done.")


if __name__ == "__main__":
    main()
