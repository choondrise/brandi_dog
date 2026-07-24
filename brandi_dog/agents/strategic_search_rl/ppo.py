from __future__ import annotations

import random
from typing import Sequence

from brandi_dog.agents.ppo_ranking.types import TrainingSample
from brandi_dog.agents.supervised_learning.model import torch

from .distill import sample_teacher_batch, teacher_distribution_loss
from .types import StrategicPPOUpdateMetrics


def strategic_ppo_update(
    actor,
    critic,
    anchor_actor,
    actor_optimizer,
    critic_optimizer,
    samples: list[TrainingSample],
    teacher_samples: Sequence[dict],
    device,
    epochs: int,
    minibatch_size: int,
    teacher_batch_size: int,
    clip_ratio: float,
    value_clip_ratio: float,
    entropy_coefficient: float,
    value_loss_coefficient: float,
    teacher_coefficient: float,
    max_grad_norm: float,
    target_kl: float,
    anchor_kl_coefficient: float,
    seed: int,
) -> StrategicPPOUpdateMetrics:
    if torch is None:
        raise ImportError("PyTorch is required for strategic PPO")
    if not samples:
        raise ValueError("Cannot update PPO without rollout samples")

    actor.train()
    critic.train()
    anchor_actor.eval()
    rng = random.Random(seed)
    metrics: dict[str, list[float]] = {
        name: []
        for name in (
            "policy",
            "value",
            "teacher",
            "teacher_kl",
            "teacher_agreement",
            "entropy",
            "approx_kl",
            "anchor_kl",
            "clip_fraction",
            "actor_grad",
            "critic_grad",
        )
    }
    early_stopped = False
    epochs_completed = 0

    for epoch in range(epochs):
        indices = list(range(len(samples)))
        rng.shuffle(indices)
        completed_epoch = True
        for start in range(0, len(indices), minibatch_size):
            minibatch = [samples[index] for index in indices[start : start + minibatch_size]]
            distribution, anchor_distribution = _actor_distributions(
                actor,
                anchor_actor,
                minibatch,
                device,
                include_anchor=anchor_kl_coefficient > 0.0,
            )
            selected = torch.tensor([sample.selected_index for sample in minibatch], dtype=torch.long, device=device)
            old_log_prob = torch.tensor([sample.old_log_prob for sample in minibatch], dtype=torch.float32, device=device)
            advantages = torch.tensor([sample.advantage for sample in minibatch], dtype=torch.float32, device=device)
            returns = torch.tensor([sample.return_value for sample in minibatch], dtype=torch.float32, device=device)
            old_values = torch.tensor([sample.old_value for sample in minibatch], dtype=torch.float32, device=device)
            critic_features = torch.tensor(
                [sample.critic_features for sample in minibatch],
                dtype=torch.float32,
                device=device,
            )

            new_log_prob = distribution.log_prob(selected)
            entropy = distribution.entropy().mean()
            log_ratio = new_log_prob - old_log_prob
            ratio = torch.exp(log_ratio)
            unclipped = ratio * advantages
            clipped = torch.clamp(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio) * advantages
            policy_loss = -torch.minimum(unclipped, clipped).mean()

            values = critic(critic_features)
            unclipped_value_loss = (values - returns).pow(2)
            clipped_values = old_values + torch.clamp(values - old_values, -value_clip_ratio, value_clip_ratio)
            clipped_value_loss = (clipped_values - returns).pow(2)
            value_loss = 0.5 * torch.maximum(unclipped_value_loss, clipped_value_loss).mean()

            anchor_kl = torch.tensor(0.0, device=device)
            if anchor_distribution is not None:
                anchor_kl = torch.distributions.kl_divergence(distribution, anchor_distribution).mean()

            teacher_loss = torch.tensor(0.0, device=device)
            teacher_kl = torch.tensor(0.0, device=device)
            teacher_agreement = torch.tensor(0.0, device=device)
            if teacher_coefficient > 0.0 and teacher_samples:
                teacher_batch = sample_teacher_batch(teacher_samples, teacher_batch_size, rng)
                teacher_loss, teacher_kl, teacher_agreement = teacher_distribution_loss(
                    actor,
                    teacher_batch,
                    device,
                )

            total_loss = (
                policy_loss
                + value_loss_coefficient * value_loss
                - entropy_coefficient * entropy
                + anchor_kl_coefficient * anchor_kl
                + teacher_coefficient * teacher_loss
            )
            actor_optimizer.zero_grad()
            critic_optimizer.zero_grad()
            total_loss.backward()
            actor_grad = torch.nn.utils.clip_grad_norm_(actor.parameters(), max_grad_norm)
            critic_grad = torch.nn.utils.clip_grad_norm_(critic.parameters(), max_grad_norm)
            actor_optimizer.step()
            critic_optimizer.step()

            with torch.no_grad():
                approximate_kl = ((ratio - 1.0) - log_ratio).mean()
                clip_fraction = ((ratio - 1.0).abs() > clip_ratio).float().mean()
            metrics["policy"].append(float(policy_loss.detach().cpu()))
            metrics["value"].append(float(value_loss.detach().cpu()))
            metrics["teacher"].append(float(teacher_loss.detach().cpu()))
            metrics["teacher_kl"].append(float(teacher_kl.detach().cpu()))
            metrics["teacher_agreement"].append(float(teacher_agreement.detach().cpu()))
            metrics["entropy"].append(float(entropy.detach().cpu()))
            metrics["approx_kl"].append(float(approximate_kl.detach().cpu()))
            metrics["anchor_kl"].append(float(anchor_kl.detach().cpu()))
            metrics["clip_fraction"].append(float(clip_fraction.detach().cpu()))
            metrics["actor_grad"].append(float(actor_grad.detach().cpu()))
            metrics["critic_grad"].append(float(critic_grad.detach().cpu()))

            if target_kl > 0.0 and float(approximate_kl) > 1.5 * target_kl:
                early_stopped = True
                completed_epoch = False
                break
        if completed_epoch:
            epochs_completed = epoch + 1
        if early_stopped:
            break

    returns_list = [sample.return_value for sample in samples]
    old_values_list = [sample.old_value for sample in samples]
    return StrategicPPOUpdateMetrics(
        policy_loss=_mean(metrics["policy"]),
        value_loss=_mean(metrics["value"]),
        teacher_loss=_mean(metrics["teacher"]),
        teacher_kl=_mean(metrics["teacher_kl"]),
        teacher_top1_agreement=_mean(metrics["teacher_agreement"]),
        entropy=_mean(metrics["entropy"]),
        approx_kl=_mean(metrics["approx_kl"]),
        anchor_kl=_mean(metrics["anchor_kl"]),
        clip_fraction=_mean(metrics["clip_fraction"]),
        actor_grad_norm=_mean(metrics["actor_grad"]),
        critic_grad_norm=_mean(metrics["critic_grad"]),
        explained_variance=_explained_variance(returns_list, old_values_list),
        epochs_completed=epochs_completed,
        minibatches=len(metrics["policy"]),
        early_stopped=early_stopped,
    )


def _actor_distributions(actor, anchor_actor, minibatch, device, include_anchor: bool):
    candidate_tensors = [
        torch.tensor(sample.candidate_features, dtype=torch.float32, device=device)
        for sample in minibatch
    ]
    lengths = [tensor.shape[0] for tensor in candidate_tensors]
    combined = torch.cat(candidate_tensors, dim=0)
    empty_state = torch.empty(0, dtype=torch.float32, device=device)
    split_scores = torch.split(actor(empty_state, combined), lengths)
    padded_scores = torch.nn.utils.rnn.pad_sequence(split_scores, batch_first=True, padding_value=-1e9)
    distribution = torch.distributions.Categorical(logits=padded_scores)
    anchor_distribution = None
    if include_anchor:
        with torch.no_grad():
            anchor_splits = torch.split(anchor_actor(empty_state, combined), lengths)
            padded_anchor = torch.nn.utils.rnn.pad_sequence(
                anchor_splits,
                batch_first=True,
                padding_value=-1e9,
            )
            anchor_distribution = torch.distributions.Categorical(logits=padded_anchor)
    return distribution, anchor_distribution


def _explained_variance(returns: list[float], predictions: list[float]) -> float:
    if len(returns) < 2:
        return 0.0
    mean_return = sum(returns) / len(returns)
    variance = sum((value - mean_return) ** 2 for value in returns) / len(returns)
    if variance <= 1e-12:
        return 0.0
    residuals = [target - prediction for target, prediction in zip(returns, predictions)]
    mean_residual = sum(residuals) / len(residuals)
    residual_variance = sum((value - mean_residual) ** 2 for value in residuals) / len(residuals)
    return 1.0 - residual_variance / variance


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0
