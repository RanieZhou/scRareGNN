# baron_intra_phase1

## Goal

Sanity-check and validate scRareGNN on the Baron intra-dataset setting.
Confirm that the model trains stably, that GNN message passing improves
over scVI + MLP, and that rare-cell recall does not collapse to zero.

## Dataset

Baron Human Pancreas (baron_human_pancreas.h5ad)

## Rare cell type

Epsilon cells (~1% of the pancreatic cell population)

## Training setting

- Reference: Baron dataset (intra-dataset; train/val/test split)
- Stage 1: scVI pretrained on reference, frozen
- Stage 2: GNN + focal + TA-LA + SupCon trained on train split
- Model selection: validation AUPRC with early stopping

## Evaluation metrics

- Primary: AUPRC
- Operating metric: Recall@FDR=0.05
- Secondary: AUROC, F1@val-threshold, calibration ECE

## Expected outputs

```
outputs/checkpoints/baron_intra_phase1/best_model.pt
outputs/metrics/baron_intra_phase1/metrics.json
outputs/logs/baron_intra_phase1/train.log
```

## Command

```bash
python experiments/baron_intra_phase1/run.py \
    --config experiments/baron_intra_phase1/config.yaml \
    --seed 42
```
