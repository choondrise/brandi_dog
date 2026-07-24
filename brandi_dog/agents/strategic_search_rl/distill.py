from __future__ import annotations

import csv
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from brandi_dog.agents.ppo_ranking.models import load_actor
from brandi_dog.agents.supervised_learning.model import torch

from .config import DistillationConfig
from .dataset import iter_teacher_samples


@dataclass(frozen=True)
class DistillationMetrics:
    loss: float
    kl: float
    top1_agreement: float
    decisions: int


class TeacherSampleStore:
    def __init__(self, dataset_dir: str | Path) -> None:
        self.samples = list(iter_teacher_samples(dataset_dir))
        if not self.samples:
            raise ValueError("Teacher dataset contains no samples")

    def split(self, validation_fraction: float, seed: int) -> tuple[list[dict], list[dict]]:
        groups: dict[tuple, list[dict]] = {}
        for index, sample in enumerate(self.samples):
            metadata = sample.get("metadata", {})
            key = (
                metadata.get("source", "unknown"),
                metadata.get("game_index", f"sample-{index}"),
            )
            groups.setdefault(key, []).append(sample)
        keys = list(groups)
        random.Random(seed).shuffle(keys)
        validation_goal = max(1, int(round(len(self.samples) * validation_fraction)))
        validation_keys: set[tuple] = set()
        validation_count = 0
        for key in keys:
            if len(validation_keys) >= len(keys) - 1:
                break
            validation_keys.add(key)
            validation_count += len(groups[key])
            if validation_count >= validation_goal:
                break
        train = [sample for key in keys if key not in validation_keys for sample in groups[key]]
        validation = [sample for key in keys if key in validation_keys for sample in groups[key]]
        if not train or not validation:
            raise ValueError("Teacher dataset needs at least two independent games/scenarios for a split")
        return train, validation


class StrategicDistiller:
    def __init__(self, config: DistillationConfig) -> None:
        if torch is None:
            raise ImportError("PyTorch is required for strategic distillation")
        config.validate()
        self.config = config
        self.output_dir = Path(config.output_dir)
        self.checkpoint_dir = self.output_dir / "checkpoints"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.device = _select_device(config.device)
        torch.manual_seed(config.seed)
        random.seed(config.seed)
        self.actor, self.feature_dim, self.hidden_dim, _ = load_actor(config.initial_model_path, self.device)
        if self.feature_dim != 270:
            raise ValueError(f"Strategic distillation requires V2 270-feature weights, got {self.feature_dim}")
        self.optimizer = torch.optim.AdamW(
            self.actor.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        store = TeacherSampleStore(config.dataset_dir)
        self.training_samples, self.validation_samples = store.split(
            config.validation_fraction,
            config.seed,
        )
        self.metrics_path = self.output_dir / "distillation_metrics.csv"
        with self.metrics_path.open("w", newline="", encoding="utf-8") as output:
            csv.DictWriter(output, fieldnames=_METRIC_FIELDS).writeheader()
        (self.output_dir / "distillation_config.json").write_text(
            json.dumps(config.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    def train(self) -> dict[str, Any]:
        best_validation_loss = math.inf
        best_path = self.checkpoint_dir / "actor_best_teacher.pt"
        started = time.monotonic()
        for epoch in range(1, self.config.epochs + 1):
            epoch_started = time.monotonic()
            learning_rate = self._set_learning_rate(epoch)
            train_metrics = self._run_epoch(self.training_samples, train=True, epoch=epoch)
            validation_metrics = self._run_epoch(self.validation_samples, train=False, epoch=epoch)
            if validation_metrics.loss < best_validation_loss:
                best_validation_loss = validation_metrics.loss
                self._save_actor(best_path, epoch, validation_metrics)
            row = {
                "epoch": epoch,
                "learning_rate": learning_rate,
                "train_loss": train_metrics.loss,
                "train_kl": train_metrics.kl,
                "train_top1_agreement": train_metrics.top1_agreement,
                "validation_loss": validation_metrics.loss,
                "validation_kl": validation_metrics.kl,
                "validation_top1_agreement": validation_metrics.top1_agreement,
                "train_decisions": train_metrics.decisions,
                "validation_decisions": validation_metrics.decisions,
                "elapsed_seconds": time.monotonic() - epoch_started,
            }
            with self.metrics_path.open("a", newline="", encoding="utf-8") as output:
                csv.DictWriter(output, fieldnames=_METRIC_FIELDS).writerow(row)
            print(
                f"Distillation epoch={epoch}/{self.config.epochs} "
                f"train_loss={train_metrics.loss:.5f} val_loss={validation_metrics.loss:.5f} "
                f"val_agreement={validation_metrics.top1_agreement:.3f}",
                flush=True,
            )

        final_path = self.checkpoint_dir / "actor_final_teacher.pt"
        final_metrics = self._run_epoch(self.validation_samples, train=False, epoch=self.config.epochs)
        self._save_actor(final_path, self.config.epochs, final_metrics)
        summary = {
            "training_samples": len(self.training_samples),
            "validation_samples": len(self.validation_samples),
            "best_validation_loss": best_validation_loss,
            "best_checkpoint": str(best_path),
            "final_checkpoint": str(final_path),
            "elapsed_seconds": time.monotonic() - started,
        }
        (self.output_dir / "distillation_summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return summary

    def _run_epoch(self, samples: Sequence[dict], train: bool, epoch: int) -> DistillationMetrics:
        self.actor.train(train)
        ordered = list(samples)
        if train:
            random.Random(self.config.seed + epoch * 101).shuffle(ordered)
        totals = _MetricAccumulator()
        for start in range(0, len(ordered), self.config.batch_decisions):
            batch = ordered[start : start + self.config.batch_decisions]
            if train:
                self.optimizer.zero_grad()
            loss, kl, agreement = teacher_distribution_loss(self.actor, batch, self.device)
            if train:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.actor.parameters(), self.config.max_grad_norm)
                self.optimizer.step()
            totals.add(
                count=len(batch),
                loss=float(loss.detach().cpu()),
                kl=float(kl.detach().cpu()),
                agreement=float(agreement.detach().cpu()),
            )
        return totals.metrics()

    def _set_learning_rate(self, epoch: int) -> float:
        progress = (epoch - 1) / max(1, self.config.epochs - 1)
        ratio = max(self.config.min_learning_rate_ratio, 1.0 - progress)
        value = self.config.learning_rate * ratio
        self.optimizer.param_groups[0]["lr"] = value
        return value

    def _save_actor(self, path: Path, epoch: int, metrics: DistillationMetrics) -> None:
        torch.save(
            {
                "model_state": {key: value.detach().cpu() for key, value in self.actor.state_dict().items()},
                "state_dim": 0,
                "action_dim": self.feature_dim,
                "hidden_dim": self.hidden_dim,
                "format": "strategic_search_teacher_distillation",
                "encoder": "v2",
                "source_checkpoint": self.config.initial_model_path,
                "teacher_dataset": self.config.dataset_dir,
                "epoch": epoch,
                "validation_loss": metrics.loss,
                "validation_top1_agreement": metrics.top1_agreement,
            },
            path,
        )


def teacher_distribution_loss(actor, samples: Sequence[dict], device):
    """Cross-entropy/KL for variable-size soft action distributions."""

    if torch is None:
        raise ImportError("PyTorch is required for teacher distribution loss")
    feature_tensors = [
        torch.as_tensor(sample["candidate_features"], dtype=torch.float32, device=device)
        for sample in samples
    ]
    lengths = [features.shape[0] for features in feature_tensors]
    combined = torch.cat(feature_tensors, dim=0)
    scores = actor(torch.empty(0, dtype=torch.float32, device=device), combined)
    split_scores = torch.split(scores, lengths)
    padded_scores = torch.nn.utils.rnn.pad_sequence(split_scores, batch_first=True, padding_value=-1e9)
    log_probabilities = torch.log_softmax(padded_scores, dim=1)

    targets = torch.zeros_like(padded_scores)
    for row, sample in enumerate(samples):
        probabilities = torch.as_tensor(sample["target_probabilities"], dtype=torch.float32, device=device)
        probabilities = probabilities / probabilities.sum().clamp_min(1e-12)
        targets[row, : probabilities.numel()] = probabilities
    loss_per_decision = -(targets * log_probabilities).sum(dim=1)
    target_logs = torch.where(targets > 0.0, torch.log(targets.clamp_min(1e-12)), torch.zeros_like(targets))
    kl_per_decision = (targets * (target_logs - log_probabilities)).sum(dim=1)
    agreement = (torch.argmax(padded_scores, dim=1) == torch.argmax(targets, dim=1)).float().mean()
    return loss_per_decision.mean(), kl_per_decision.mean(), agreement


class _MetricAccumulator:
    def __init__(self) -> None:
        self.count = 0
        self.loss = 0.0
        self.kl = 0.0
        self.agreement = 0.0

    def add(self, count: int, loss: float, kl: float, agreement: float) -> None:
        self.count += count
        self.loss += count * loss
        self.kl += count * kl
        self.agreement += count * agreement

    def metrics(self) -> DistillationMetrics:
        divisor = max(1, self.count)
        return DistillationMetrics(
            loss=self.loss / divisor,
            kl=self.kl / divisor,
            top1_agreement=self.agreement / divisor,
            decisions=self.count,
        )


def sample_teacher_batch(
    samples: Sequence[dict],
    batch_size: int,
    rng: random.Random,
) -> list[dict]:
    if not samples:
        return []
    if len(samples) <= batch_size:
        return list(samples)
    return [samples[rng.randrange(len(samples))] for _ in range(batch_size)]


def _select_device(device: str):
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    selected = torch.device(device)
    if selected.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return selected


_METRIC_FIELDS = (
    "epoch",
    "learning_rate",
    "train_loss",
    "train_kl",
    "train_top1_agreement",
    "validation_loss",
    "validation_kl",
    "validation_top1_agreement",
    "train_decisions",
    "validation_decisions",
    "elapsed_seconds",
)
