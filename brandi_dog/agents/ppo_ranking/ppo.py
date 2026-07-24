from __future__ import annotations

import random
from typing import Iterable

from brandi_dog.agents.supervised_learning.model import torch

from .types import GameTrajectory, PPOUpdateMetrics, TrainingSample


def build_training_samples(
    trajectories: Iterable[GameTrajectory],
    critic,
    device,
    gamma: float,
    gae_lambda: float,
) -> list[TrainingSample]:
    """Calculate old values and GAE over complete team-decision trajectories."""

    if torch is None:
        raise ImportError("PyTorch is required for PPO training")
    usable = [trajectory for trajectory in trajectories if trajectory.decisions]
    if not usable:
        return []

    all_features = [decision.critic_features for trajectory in usable for decision in trajectory.decisions]
    with torch.no_grad():
        value_tensor = critic(torch.tensor(all_features, dtype=torch.float32, device=device))
    values = [float(value) for value in value_tensor.detach().cpu().tolist()]

    samples: list[TrainingSample] = []
    cursor = 0
    for trajectory in usable:
        count = len(trajectory.decisions)
        trajectory_values = values[cursor : cursor + count]
        cursor += count
        advantages = [0.0 for _ in range(count)]
        gae = 0.0
        next_value = 0.0
        for index in range(count - 1, -1, -1):
            decision = trajectory.decisions[index]
            delta = decision.reward + gamma * next_value - trajectory_values[index]
            gae = delta + gamma * gae_lambda * gae
            advantages[index] = gae
            next_value = trajectory_values[index]
        for decision, value, advantage in zip(trajectory.decisions, trajectory_values, advantages):
            samples.append(
                TrainingSample(
                    candidate_features=decision.candidate_features,
                    selected_index=decision.selected_index,
                    old_log_prob=decision.old_log_prob,
                    critic_features=decision.critic_features,
                    old_value=value,
                    advantage=advantage,
                    return_value=advantage + value,
                )
            )

    advantages_tensor = torch.tensor([sample.advantage for sample in samples], dtype=torch.float32)
    if advantages_tensor.numel() > 1:
        std = float(advantages_tensor.std(unbiased=False))
        if std > 1e-8:
            normalized = (advantages_tensor - advantages_tensor.mean()) / (advantages_tensor.std(unbiased=False) + 1e-8)
            for sample, value in zip(samples, normalized.tolist()):
                sample.advantage = float(value)
    return samples


def ppo_update(
    actor,
    critic,
    anchor_actor,
    actor_optimizer,
    critic_optimizer,
    samples: list[TrainingSample],
    device,
    epochs: int,
    minibatch_size: int,
    clip_ratio: float,
    value_clip_ratio: float,
    entropy_coef: float,
    value_loss_coef: float,
    max_grad_norm: float,
    target_kl: float,
    anchor_kl_coef: float,
    seed: int,
) -> PPOUpdateMetrics:
    if torch is None:
        raise ImportError("PyTorch is required for PPO training")
    if not samples:
        raise ValueError("Cannot run a PPO update without samples")

    actor.train()
    critic.train()
    anchor_actor.eval()
    randomizer = random.Random(seed)
    policy_losses: list[float] = []
    value_losses: list[float] = []
    entropies: list[float] = []
    approximate_kls: list[float] = []
    anchor_kls: list[float] = []
    clip_fractions: list[float] = []
    actor_grad_norms: list[float] = []
    critic_grad_norms: list[float] = []
    early_stopped = False
    epochs_completed = 0

    for epoch in range(epochs):
        indices = list(range(len(samples)))
        randomizer.shuffle(indices)
        completed_epoch = True
        for start in range(0, len(indices), minibatch_size):
            minibatch = [samples[index] for index in indices[start : start + minibatch_size]]
            distribution, anchor_distribution = _actor_distributions(
                actor,
                anchor_actor,
                minibatch,
                device,
                include_anchor=anchor_kl_coef > 0.0,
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
            if anchor_distribution is not None and anchor_kl_coef > 0.0:
                anchor_kl = torch.distributions.kl_divergence(distribution, anchor_distribution).mean()

            total_loss = (
                policy_loss
                + value_loss_coef * value_loss
                - entropy_coef * entropy
                + anchor_kl_coef * anchor_kl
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
            policy_losses.append(float(policy_loss.detach().cpu()))
            value_losses.append(float(value_loss.detach().cpu()))
            entropies.append(float(entropy.detach().cpu()))
            approximate_kls.append(float(approximate_kl.detach().cpu()))
            anchor_kls.append(float(anchor_kl.detach().cpu()))
            clip_fractions.append(float(clip_fraction.detach().cpu()))
            actor_grad_norms.append(float(actor_grad.detach().cpu()))
            critic_grad_norms.append(float(critic_grad.detach().cpu()))

            if target_kl > 0.0 and float(approximate_kl) > 1.5 * target_kl:
                early_stopped = True
                completed_epoch = False
                break
        if completed_epoch:
            epochs_completed = epoch + 1
        if early_stopped:
            break

    returns = [sample.return_value for sample in samples]
    old_values = [sample.old_value for sample in samples]
    return PPOUpdateMetrics(
        policy_loss=_mean(policy_losses),
        value_loss=_mean(value_losses),
        entropy=_mean(entropies),
        approx_kl=_mean(approximate_kls),
        anchor_kl=_mean(anchor_kls),
        clip_fraction=_mean(clip_fractions),
        actor_grad_norm=_mean(actor_grad_norms),
        critic_grad_norm=_mean(critic_grad_norms),
        explained_variance=_explained_variance(returns, old_values),
        epochs_completed=epochs_completed,
        minibatches=len(policy_losses),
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
    scores = actor(empty_state, combined)
    split_scores = torch.split(scores, lengths)
    padded_scores = torch.nn.utils.rnn.pad_sequence(
        split_scores,
        batch_first=True,
        padding_value=-1e9,
    )
    distribution = torch.distributions.Categorical(logits=padded_scores)
    anchor_distribution = None
    if include_anchor:
        with torch.no_grad():
            anchor_scores = anchor_actor(empty_state, combined)
            anchor_splits = torch.split(anchor_scores, lengths)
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
