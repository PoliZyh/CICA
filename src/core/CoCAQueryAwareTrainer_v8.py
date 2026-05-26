"""
CoCA Query-Aware Trainer V8

V8改进点：
1. 使用新的归一化共现图构建规则
2. 保持V7训练流程与损失设计
3. 便于与V7做单变量对比实验
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from torch.utils.data import DataLoader
from typing import Optional, Dict, Tuple
import numpy as np

from .CoCAQueryAware_v8 import CoCAQueryAwareV8
from src.config import Config
from src.infrastructure.Metric import Metric
from src.infrastructure.early_stopping import EarlyStopping
from src.infrastructure.loss import OrthogonalLoss


class FeatureDiversityLoss(nn.Module):
    def __init__(self, margin: float = 0.5):
        super().__init__()
        self.margin = margin

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        features = F.normalize(features, dim=-1)
        sim_matrix = torch.matmul(features, features.t())
        B = features.size(0)
        mask = ~torch.eye(B, dtype=torch.bool, device=features.device)
        off_diag = sim_matrix[mask]
        loss = F.relu(off_diag - self.margin).mean()
        return loss


class CoCAQueryAwareTrainerV8:
    def __init__(
            self,
            model: CoCAQueryAwareV8,
            config: Config,
            train_loader: DataLoader,
            val_loader: DataLoader,
            test_loader: DataLoader
    ):
        self.model = model
        self.config = config
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader

        self.device = config.device
        self.model.to(self.device)

        self.num_epochs = config.epoch
        self.grad_clip = config.grad_clip
        self.val_interval = config.val_interval
        self.topk_list = config.topk_list

        self.optimizer = config.optimizer(
            model.parameters(),
            lr=config.lr,
            weight_decay=config.weight_decay,
            **config.optimizer_params
        )

        pretrain_params = (
                list(model.shared_encoder.parameters()) +
                list(model.func_proj.parameters()) +
                list(model.context_proj.parameters()) +
                list(model.context_classifier.parameters())
        )
        self.pretrain_optimizer = config.optimizer(
            pretrain_params,
            lr=config.lr,
            weight_decay=config.weight_decay
        )

        self.main_criterion = config.loss_fn(**config.loss_fn_params)
        self.context_criterion = nn.BCEWithLogitsLoss()
        self.orth_criterion = OrthogonalLoss()
        self.diversity_criterion = FeatureDiversityLoss(margin=config.diversity_margin)

        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer, T_0=20, T_mult=2, eta_min=1e-6
        )

        self.early_stopping = EarlyStopping(
            patience=config.patience,
            path=config.model_save_path
        )

    def _compute_adaptive_weight(
            self,
            difficulty: torch.Tensor,
            prediction: torch.Tensor,
            target: torch.Tensor
    ) -> torch.Tensor:
        confidence = torch.abs(prediction - 0.5) * 2
        confidence_weight = 1 - confidence.mean(dim=1, keepdim=True)
        difficulty_weight = difficulty
        weight = 0.5 * confidence_weight + 0.5 * difficulty_weight
        weight = weight / (weight.mean() + 1e-8)
        return weight.squeeze()

    def _compute_gate_smoothness_loss(self, gate: torch.Tensor) -> torch.Tensor:
        diff = gate[:, 1:] - gate[:, :-1]
        return (diff ** 2).mean()

    def train_step_pretrain(self, batch_data: Dict) -> float:
        self.pretrain_optimizer.zero_grad()

        indices = batch_data["index"].to(self.device)
        categories = batch_data["category"].float().to(self.device)

        outputs = self.model.forward_pretrain(indices)

        loss_context = self.context_criterion(outputs["context_pred"], categories)
        loss_orth = self.orth_criterion(outputs["m_func"], outputs["m_context"])
        loss_diversity = self.diversity_criterion(outputs["m_func"])

        total_loss = (
                loss_context +
                self.config.lambda_orth * loss_orth +
                self.config.lambda_diversity * loss_diversity
        )

        total_loss.backward()
        if self.config.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
        self.pretrain_optimizer.step()

        return total_loss.item()

    def train_step_full(self, batch_data: Dict) -> Tuple[float, Dict[str, float]]:
        self.optimizer.zero_grad()

        indices = batch_data["index"].to(self.device)
        targets = batch_data["used_api"].float().to(self.device)
        categories = batch_data["category"].float().to(self.device)

        outputs = self.model.forward(indices, is_training=True)

        with torch.no_grad():
            sample_weights = self._compute_adaptive_weight(
                outputs["difficulty"],
                outputs["prediction"].detach(),
                targets
            )

        loss_per_sample = F.binary_cross_entropy(
            outputs["prediction"], targets, reduction='none'
        ).mean(dim=1)
        loss_main = (loss_per_sample * sample_weights).mean()

        loss_context = self.context_criterion(outputs["context_pred"], categories)
        loss_orth = self.orth_criterion(outputs["m_func"], outputs["m_context"])
        loss_diversity = self.diversity_criterion(outputs["m_func"])
        loss_gate_smooth = self._compute_gate_smoothness_loss(outputs["gate"])
        loss_gate_diversity = -outputs["gate"].var()

        total_loss = (
                loss_main +
                self.config.lambda_context * loss_context +
                self.config.lambda_orth * loss_orth +
                self.config.lambda_diversity * loss_diversity +
                self.config.lambda_gate_smooth * loss_gate_smooth +
                self.config.lambda_gate_div * loss_gate_diversity
        )

        total_loss.backward()

        if self.config.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)

        self.optimizer.step()

        edge_type = outputs["edge_type"]
        cooccur_ratio = (edge_type == 0).float().mean().item()
        semantic_ratio = (edge_type == 1).float().mean().item()

        loss_dict = {
            "total": total_loss.item(),
            "main": loss_main.item(),
            "context": loss_context.item(),
            "orth": loss_orth.item(),
            "diversity": loss_diversity.item(),
            "gate_mean": outputs["gate"].mean().item(),
            "gate_std": outputs["gate"].std().item(),
            "cooccur_ratio": cooccur_ratio,
            "semantic_ratio": semantic_ratio
        }

        return total_loss.item(), loss_dict

    def pretrain(self, epochs: int = 20):
        print(f"\n[INFO] === Pre-training V8 for {epochs} epochs ===")

        for epoch in range(epochs):
            self.model.train()
            total_loss = 0

            with tqdm(self.train_loader, desc=f"Pretrain {epoch + 1}/{epochs}") as pbar:
                for batch_data in pbar:
                    loss = self.train_step_pretrain(batch_data)
                    total_loss += loss

            avg_loss = total_loss / len(self.train_loader)
            print(f"[INFO] Pretrain Epoch {epoch + 1} - Loss: {avg_loss:.4f}")

        print("[INFO] === Pre-training V8 Done ===\n")

    def train(self) -> None:
        print("[INFO] === Joint Training V8 ===")

        try:
            for epoch in range(self.num_epochs):
                self.model.train()

                with tqdm(self.train_loader, desc=f"Train {epoch + 1}/{self.num_epochs}") as pbar:
                    for batch_data in pbar:
                        self.train_step_full(batch_data)

                self.scheduler.step()

                if (epoch + 1) % self.val_interval == 0:
                    val_loss, val_metrics = self.evaluate(epoch)

                    if self.config.early_stop_metric.lower() == "loss":
                        early_stop_value = -val_loss
                    else:
                        metric_name = self.config.early_stop_metric
                        k_idx = self.topk_list.index(self.config.early_stop_k)
                        early_stop_value = val_metrics[metric_name][k_idx]

                    self.early_stopping(early_stop_value, self.model)
                    if self.early_stopping.early_stop:
                        print(f"[INFO] Early stopping at epoch {epoch + 1}")
                        break

        except KeyboardInterrupt:
            print("[WARNING] Interrupted")
        except Exception as e:
            print(f"[ERROR] {e}")
            raise

    def test(self) -> Tuple[float, Dict[str, np.ndarray]]:
        print("\n[INFO] === Testing V8 ===")
        test_loss, test_metrics = self.evaluate(test=True)
        return test_loss, test_metrics

    @torch.no_grad()
    def evaluate(self, epoch: Optional[int] = None, test: bool = False) -> Tuple[float, Dict]:
        self.model.eval()

        loader = self.test_loader if test else self.val_loader
        phase = "Test" if test else "Val"

        if test:
            best_model = torch.load(self.config.model_save_path, map_location=self.device)
            self.model.load_state_dict(best_model)

        total_loss = 0
        metric = Metric(self.topk_list)

        all_predictions = []
        all_targets = []

        for batch_data in tqdm(loader, desc=f"{phase} Eval"):
            indices = batch_data["index"].to(self.device)
            targets = batch_data["used_api"].float().to(self.device)

            outputs = self.model.forward(indices, is_training=False)
            predictions = outputs["prediction"]

            loss = self.main_criterion(predictions, targets)
            total_loss += loss.item()

            all_predictions.append(predictions.cpu())
            all_targets.append(batch_data["used_api"])

        all_predictions = torch.cat(all_predictions, dim=0)
        all_targets = torch.cat(all_targets, dim=0)

        metric.update(all_targets, all_predictions)

        avg_loss = total_loss / len(loader)
        metric_results = metric.compute()

        return avg_loss, metric_results
