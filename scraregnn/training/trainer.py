"""scRareGNN full-graph trainer.

Training schedule:
  - Epochs 0..warmup_epochs-1: L = alpha*L_focal + beta*L_tala
  - Epochs warmup_epochs+:    L = alpha*L_focal + beta*L_tala + gamma*L_supcon

SupCon auto-disables when rare training cells < supcon_min_cells (default 50).
When enabled, SupCon is computed on a balanced mini-batch, not the full graph.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from scraregnn.losses.focal import BinaryFocalLoss
from scraregnn.losses.tala import TALALoss
from scraregnn.losses.supcon import SupervisedContrastiveLoss
from scraregnn.training.memory_bank import RareMemoryBank
from scraregnn.training.callbacks import EarlyStopping
from scraregnn.evaluation.metrics import compute_auprc
from scraregnn.utils.logging import get_logger
from scraregnn.utils.io import save_checkpoint


logger = get_logger(__name__)


class Trainer:
    """Full-graph trainer for scRareGNN.

    Parameters
    ----------
    model            : ScRareGNN instance
    device           : 'cpu' | 'cuda:X' | 'mps'
    alpha            : focal loss weight
    beta             : TA-LA loss weight
    gamma            : SupCon loss weight
    focal_alpha      : rare-class weight inside focal loss
    focal_gamma      : focusing exponent
    lambda_topo      : TA-LA logit boost scale
    supcon_temp      : SupCon temperature
    supcon_batch     : number of nodes sampled for SupCon each epoch
    supcon_min_rare  : guaranteed rare nodes in SupCon mini-batch
    supcon_min_cells : minimum rare training cells to enable SupCon at all
    bank_size        : rare memory bank queue size
    warmup_epochs    : epochs before SupCon is activated
    min_epochs       : minimum epochs before early stopping can trigger
    lr               : learning rate (AdamW)
    weight_decay     : AdamW weight decay
    patience         : early-stopping patience (validation AUPRC)
    """

    def __init__(
        self,
        model: nn.Module,
        device: str = "cpu",
        alpha: float = 1.0,
        beta: float = 0.5,
        gamma: float = 0.3,
        focal_alpha: float = 0.75,
        focal_gamma: float = 2.0,
        lambda_topo: float = 0.5,
        supcon_temp: float = 0.1,
        supcon_batch: int = 256,
        supcon_min_rare: int = 32,
        supcon_min_cells: int = 50,
        bank_size: int = 256,
        warmup_epochs: int = 5,
        min_epochs: int = 10,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        patience: int = 20,
        max_grad_norm: float = 0.0,
        max_epochs: int = 200,
    ) -> None:
        self.model = model.to(device)
        self.device = device
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.warmup_epochs = warmup_epochs
        self.min_epochs = min_epochs
        self.supcon_batch = supcon_batch
        self.supcon_min_rare = supcon_min_rare
        self.supcon_min_cells = supcon_min_cells
        self.max_grad_norm = max_grad_norm

        self.focal_loss = BinaryFocalLoss(alpha=focal_alpha, gamma=focal_gamma)
        self.tala_loss = TALALoss(lambda_topo=lambda_topo)
        self.supcon_loss = SupervisedContrastiveLoss(temperature=supcon_temp)

        self.memory_bank = RareMemoryBank(size=bank_size, device=device)
        self.early_stopping = EarlyStopping(patience=patience, mode="max")

        self.optimizer = optim.AdamW(model.parameters(), lr=lr,
                                     weight_decay=weight_decay)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=max_epochs, eta_min=1e-5
        )
        self._supcon_enabled: bool | None = None  # determined at train() time

    def _to_device(self, *tensors: torch.Tensor) -> list[torch.Tensor]:
        return [t.to(self.device) for t in tensors]

    def _sample_supcon_batch(self, t_labels: torch.Tensor) -> torch.Tensor:
        rare_idx = torch.where(t_labels == 1)[0]
        common_idx = torch.where(t_labels == 0)[0]
        n_rare = min(self.supcon_min_rare, len(rare_idx))
        n_common = min(self.supcon_batch - n_rare, len(common_idx))
        rare_sample = rare_idx[torch.randint(len(rare_idx), (n_rare,),
                                             device=t_labels.device)]
        if n_common <= len(common_idx):
            perm = torch.randperm(len(common_idx), device=t_labels.device)[:n_common]
        else:
            perm = torch.randint(len(common_idx), (n_common,), device=t_labels.device)
        common_sample = common_idx[perm]
        return torch.cat([rare_sample, common_sample])

    def train(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        labels: torch.Tensor,
        train_mask: torch.Tensor,
        val_mask: torch.Tensor,
        difficulty: torch.Tensor,
        max_epochs: int = 200,
        checkpoint_path: str | None = None,
    ) -> dict[str, Any]:
        x, edge_index, labels, train_mask, val_mask, difficulty = self._to_device(
            x, edge_index, labels, train_mask, val_mask, difficulty
        )

        # Auto-detect whether SupCon should be enabled
        n_rare_train = (labels[train_mask] == 1).sum().item()
        self._supcon_enabled = (self.gamma > 0 and
                                n_rare_train >= self.supcon_min_cells)
        if not self._supcon_enabled:
            logger.info(
                f"SupCon auto-disabled: {n_rare_train} rare training cells "
                f"< threshold {self.supcon_min_cells}"
            )
        else:
            logger.info(
                f"SupCon enabled: {n_rare_train} rare training cells "
                f"(threshold {self.supcon_min_cells})"
            )

        best_state: dict | None = None
        history: list[dict] = []

        pbar = tqdm(range(max_epochs), desc="Training", unit="epoch",
                    dynamic_ncols=True)

        for epoch in pbar:
            self.model.train()
            self.optimizer.zero_grad()

            z, logits, proj = self.model(x, edge_index)

            t_logits = logits[train_mask]
            t_labels = labels[train_mask]
            t_diff = difficulty[train_mask]
            t_proj = proj[train_mask]

            l_focal = self.focal_loss(t_logits, t_labels)
            l_tala = self.tala_loss(t_logits, t_labels, t_diff)
            loss = self.alpha * l_focal + self.beta * l_tala

            l_supcon = torch.tensor(0.0, device=self.device)

            if self._supcon_enabled:
                rare_mask_train = t_labels == 1
                if rare_mask_train.any():
                    self.memory_bank.enqueue(t_proj[rare_mask_train])

                if epoch >= self.warmup_epochs and self.memory_bank.is_ready:
                    sc_idx = self._sample_supcon_batch(t_labels)
                    bank_emb, bank_lbl = self.memory_bank.get()
                    l_supcon = self.supcon_loss(
                        t_proj[sc_idx], t_labels[sc_idx], bank_emb, bank_lbl
                    )
                    loss = loss + self.gamma * l_supcon

            loss.backward()
            if self.max_grad_norm > 0:
                nn.utils.clip_grad_norm_(self.model.parameters(),
                                         self.max_grad_norm)
            self.optimizer.step()
            self.scheduler.step()

            val_auprc = self._eval_auprc(x, edge_index, labels, val_mask)

            history.append({
                "epoch": epoch,
                "loss": loss.item(),
                "focal": l_focal.item(),
                "tala": l_tala.item(),
                "supcon": l_supcon.item(),
                "val_auprc": val_auprc,
            })

            if self._supcon_enabled:
                phase = "warmup" if epoch < self.warmup_epochs else "full"
            else:
                phase = "focal+tala"
            pbar.set_postfix(
                loss=f"{loss.item():.4f}",
                focal=f"{l_focal.item():.4f}",
                supcon=f"{l_supcon.item():.4f}",
                val_auprc=f"{val_auprc:.4f}",
                phase=phase,
                refresh=False,
            )

            if epoch >= self.min_epochs:
                should_stop = self.early_stopping.step(val_auprc, epoch)
            else:
                self.early_stopping.step(val_auprc, epoch)
                should_stop = False

            if self.early_stopping.improved:
                best_state = {
                    "epoch": epoch,
                    "model_state": {k: v.cpu().clone()
                                    for k, v in self.model.state_dict().items()},
                    "val_auprc": val_auprc,
                }
                if checkpoint_path is not None:
                    save_checkpoint(best_state, checkpoint_path)

            if should_stop:
                pbar.write(
                    f"Early stopping at epoch {epoch+1} "
                    f"(best val AUPRC={self.early_stopping.best:.4f})"
                )
                break

        pbar.close()
        logger.info(f"Training finished. Best val AUPRC={self.early_stopping.best:.4f}")

        if best_state is not None:
            self.model.load_state_dict(best_state["model_state"])

        return {"history": history, "best_val_auprc": self.early_stopping.best}

    @torch.no_grad()
    def _eval_auprc(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        labels: torch.Tensor,
        mask: torch.Tensor,
    ) -> float:
        self.model.eval()
        proba = self.model.predict_proba(x, edge_index)
        return compute_auprc(labels[mask].cpu().numpy(), proba[mask].cpu().numpy())
