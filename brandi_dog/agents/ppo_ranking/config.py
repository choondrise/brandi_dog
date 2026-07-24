from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class OpponentMix:
    """Probabilities used to choose the opposing team for one game."""

    advanced: float = 0.80
    ranking: float = 0.10
    variants: float = 0.10
    snapshots: float = 0.0

    def validate(self, name: str) -> None:
        values = (self.advanced, self.ranking, self.variants, self.snapshots)
        if any(value < 0.0 for value in values):
            raise ValueError(f"{name} opponent probabilities must be non-negative")
        if abs(sum(values) - 1.0) > 1e-6:
            raise ValueError(f"{name} opponent probabilities must sum to 1.0")


@dataclass(frozen=True)
class PPOTrainingConfig:
    initial_model_path: str
    output_dir: str
    total_games: int = 150_000
    seed: int = 1
    device: str = "auto"
    encoder: str = "v2"

    games_per_batch: int = 128
    rollout_workers: int = 1
    torch_threads_per_worker: int = 1
    max_turns: int = 1_000
    drop_capped_games: bool = True

    actor_learning_rate: float = 3e-5
    critic_learning_rate: float = 1e-4
    min_learning_rate_ratio: float = 0.10
    ppo_epochs: int = 4
    minibatch_decisions: int = 2_048
    clip_ratio: float = 0.10
    value_clip_ratio: float = 0.20
    gamma: float = 0.997
    gae_lambda: float = 0.95
    entropy_start: float = 0.005
    entropy_end: float = 0.001
    value_loss_coef: float = 0.50
    max_grad_norm: float = 0.50
    target_kl: float = 0.01
    anchor_kl_start: float = 0.01
    anchor_kl_end_fraction: float = 0.20

    shaping_scale: float = 0.15
    win_reward: float = 1.0
    loss_reward: float = -1.0
    capped_reward: float = 0.0

    warmup_end_fraction: float = 0.15
    target_phase_start_fraction: float = 0.75
    warmup_mix: OpponentMix = field(
        default_factory=lambda: OpponentMix(advanced=0.70, ranking=0.20, variants=0.10, snapshots=0.0)
    )
    main_mix: OpponentMix = field(
        default_factory=lambda: OpponentMix(advanced=0.80, ranking=0.10, variants=0.05, snapshots=0.05)
    )
    target_mix: OpponentMix = field(
        default_factory=lambda: OpponentMix(advanced=0.90, ranking=0.0, variants=0.0, snapshots=0.10)
    )
    swap_policy: str = "heuristic"

    checkpoint_every_games: int = 5_000
    snapshot_every_games: int = 10_000
    evaluation_every_games: int = 5_000
    evaluation_games: int = 500
    final_evaluation_games: int = 2_000
    evaluation_seed_offset: int = 10_000_000
    final_evaluation_seed_offset: int = 20_000_000
    keep_snapshot_limit: int = 12
    resume_path: str | None = None

    def validate(self) -> None:
        if not Path(self.initial_model_path).is_file():
            raise ValueError(f"Initial model does not exist: {self.initial_model_path}")
        if self.total_games < 1:
            raise ValueError("total_games must be at least 1")
        if self.games_per_batch < 1:
            raise ValueError("games_per_batch must be at least 1")
        if self.rollout_workers < 1:
            raise ValueError("rollout_workers must be at least 1")
        if self.torch_threads_per_worker < 1:
            raise ValueError("torch_threads_per_worker must be at least 1")
        if self.max_turns < 1:
            raise ValueError("max_turns must be at least 1")
        if self.ppo_epochs < 1 or self.minibatch_decisions < 1:
            raise ValueError("ppo_epochs and minibatch_decisions must be positive")
        if not 0.0 < self.clip_ratio < 1.0:
            raise ValueError("clip_ratio must be between 0 and 1")
        if not 0.0 < self.gamma <= 1.0 or not 0.0 <= self.gae_lambda <= 1.0:
            raise ValueError("gamma and gae_lambda must be in their valid ranges")
        if not 0.0 <= self.min_learning_rate_ratio <= 1.0:
            raise ValueError("min_learning_rate_ratio must be between 0 and 1")
        if not 0.0 <= self.warmup_end_fraction < self.target_phase_start_fraction <= 1.0:
            raise ValueError("Opponent phase boundaries are invalid")
        if self.swap_policy not in {"heuristic", "advanced"}:
            raise ValueError("swap_policy must be 'heuristic' or 'advanced'")
        if self.encoder != "v2":
            raise ValueError("The PPO trainer currently requires the V2 encoder")
        for name, mix in (
            ("warmup", self.warmup_mix),
            ("main", self.main_mix),
            ("target", self.target_mix),
        ):
            mix.validate(name)
        for interval_name in (
            "checkpoint_every_games",
            "snapshot_every_games",
            "evaluation_every_games",
        ):
            if getattr(self, interval_name) < 1:
                raise ValueError(f"{interval_name} must be at least 1")
        if self.evaluation_games < 0 or self.final_evaluation_games < 0:
            raise ValueError("Evaluation game counts cannot be negative")
        if self.evaluation_seed_offset < 0 or self.final_evaluation_seed_offset < 0:
            raise ValueError("Evaluation seed offsets cannot be negative")
        if self.final_evaluation_games and self.evaluation_seed_offset == self.final_evaluation_seed_offset:
            raise ValueError("Validation and final evaluation must use different seed offsets")

    def phase_for_game(self, game_number: int) -> tuple[str, OpponentMix]:
        fraction = min(1.0, max(0.0, game_number / max(1, self.total_games)))
        if fraction < self.warmup_end_fraction:
            return "warmup", self.warmup_mix
        if fraction < self.target_phase_start_fraction:
            return "main", self.main_mix
        return "target", self.target_mix

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
