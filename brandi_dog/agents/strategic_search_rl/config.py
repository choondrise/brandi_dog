from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RolloutPolicyMix:
    """Policy probabilities used after a teacher candidate is applied."""

    advanced: float = 0.50
    ranking: float = 0.25
    snapshots: float = 0.25

    def validate(self) -> None:
        values = (self.advanced, self.ranking, self.snapshots)
        if any(value < 0.0 for value in values):
            raise ValueError("Rollout policy probabilities must be non-negative")
        if abs(sum(values) - 1.0) > 1e-6:
            raise ValueError("Rollout policy probabilities must sum to 1.0")


@dataclass(frozen=True)
class SearchConfig:
    """Bounded imperfect-information search used only to build teacher labels."""

    frontier_size: int = 6
    initial_determinizations: int = 4
    maximum_determinizations: int = 8
    uncertainty_multiplier: float = 1.5
    score_temperature: float = 0.20
    beam_min_width: int = 8
    beam_max_width: int = 32
    max_rollout_turn_padding: int = 8
    rollout_mix: RolloutPolicyMix = field(default_factory=RolloutPolicyMix)

    def validate(self) -> None:
        if self.frontier_size < 1:
            raise ValueError("frontier_size must be positive")
        if self.initial_determinizations < 1:
            raise ValueError("initial_determinizations must be positive")
        if self.maximum_determinizations < self.initial_determinizations:
            raise ValueError("maximum_determinizations cannot be smaller than the initial count")
        if self.uncertainty_multiplier < 0.0:
            raise ValueError("uncertainty_multiplier cannot be negative")
        if self.score_temperature <= 0.0:
            raise ValueError("score_temperature must be positive")
        if not 1 <= self.beam_min_width <= self.beam_max_width:
            raise ValueError("Beam widths are invalid")
        if self.max_rollout_turn_padding < 0:
            raise ValueError("max_rollout_turn_padding cannot be negative")
        self.rollout_mix.validate()


@dataclass(frozen=True)
class TeacherDatasetConfig:
    initial_model_path: str
    output_dir: str
    target_states: int = 20_000
    natural_fraction: float = 0.80
    shard_size: int = 256
    seed: int = 1
    max_games: int = 50_000
    max_turns_per_game: int = 1_000
    device: str = "auto"
    snapshot_paths: tuple[str, ...] = ()
    search: SearchConfig = field(default_factory=SearchConfig)

    def validate(self) -> None:
        if not Path(self.initial_model_path).is_file():
            raise ValueError(f"Initial model does not exist: {self.initial_model_path}")
        if self.target_states < 1:
            raise ValueError("target_states must be positive")
        if not 0.0 <= self.natural_fraction <= 1.0:
            raise ValueError("natural_fraction must be between 0 and 1")
        if self.shard_size < 1:
            raise ValueError("shard_size must be positive")
        if self.max_games < 1 or self.max_turns_per_game < 1:
            raise ValueError("Game limits must be positive")
        missing = [path for path in self.snapshot_paths if not Path(path).is_file()]
        if missing:
            raise ValueError(f"Snapshot models do not exist: {missing}")
        self.search.validate()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class DistillationConfig:
    initial_model_path: str
    dataset_dir: str
    output_dir: str
    epochs: int = 20
    batch_decisions: int = 256
    learning_rate: float = 1e-4
    min_learning_rate_ratio: float = 0.10
    validation_fraction: float = 0.10
    weight_decay: float = 1e-5
    max_grad_norm: float = 1.0
    seed: int = 1
    device: str = "auto"

    def validate(self) -> None:
        if not Path(self.initial_model_path).is_file():
            raise ValueError(f"Initial model does not exist: {self.initial_model_path}")
        if not Path(self.dataset_dir).is_dir():
            raise ValueError(f"Teacher dataset directory does not exist: {self.dataset_dir}")
        if self.epochs < 1 or self.batch_decisions < 1:
            raise ValueError("epochs and batch_decisions must be positive")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if not 0.0 <= self.min_learning_rate_ratio <= 1.0:
            raise ValueError("min_learning_rate_ratio must be between 0 and 1")
        if not 0.0 < self.validation_fraction < 0.5:
            raise ValueError("validation_fraction must be between 0 and 0.5")
        if self.weight_decay < 0.0 or self.max_grad_norm <= 0.0:
            raise ValueError("weight_decay and max_grad_norm are invalid")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TrainingOpponentMix:
    advanced: float
    ranking: float
    snapshots: float

    def validate(self, name: str) -> None:
        values = (self.advanced, self.ranking, self.snapshots)
        if any(value < 0.0 for value in values):
            raise ValueError(f"{name} opponent probabilities must be non-negative")
        if abs(sum(values) - 1.0) > 1e-6:
            raise ValueError(f"{name} opponent probabilities must sum to 1.0")


@dataclass(frozen=True)
class StrategicPPOConfig:
    initial_model_path: str
    baseline_model_path: str
    teacher_dataset_dir: str
    output_dir: str
    total_games: int = 150_000
    seed: int = 1
    device: str = "auto"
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
    teacher_batch_decisions: int = 256
    clip_ratio: float = 0.10
    value_clip_ratio: float = 0.20
    gamma: float = 0.997
    gae_lambda: float = 0.95
    entropy_start: float = 0.005
    entropy_end: float = 0.001
    value_loss_coefficient: float = 0.50
    max_grad_norm: float = 0.50
    target_kl: float = 0.01
    anchor_kl_start: float = 0.005
    anchor_kl_end_fraction: float = 0.20
    teacher_coefficient_start: float = 0.05
    teacher_coefficient_end: float = 0.005
    teacher_decay_fraction: float = 0.75

    shaping_scale: float = 0.15
    win_reward: float = 1.0
    loss_reward: float = -1.0
    capped_reward: float = 0.0

    warmup_end_fraction: float = 0.20
    target_phase_start_fraction: float = 0.70
    warmup_mix: TrainingOpponentMix = field(
        default_factory=lambda: TrainingOpponentMix(advanced=0.50, ranking=0.35, snapshots=0.15)
    )
    main_mix: TrainingOpponentMix = field(
        default_factory=lambda: TrainingOpponentMix(advanced=0.70, ranking=0.10, snapshots=0.20)
    )
    target_mix: TrainingOpponentMix = field(
        default_factory=lambda: TrainingOpponentMix(advanced=0.85, ranking=0.0, snapshots=0.15)
    )

    checkpoint_every_games: int = 5_000
    snapshot_every_games: int = 10_000
    evaluation_every_games: int = 5_000
    evaluation_games: int = 500
    final_evaluation_games: int = 5_000
    evaluation_seed_offset: int = 30_000_000
    final_evaluation_seed_offset: int = 40_000_000
    keep_snapshot_limit: int = 12
    resume_path: str | None = None

    def validate(self) -> None:
        if not Path(self.initial_model_path).is_file():
            raise ValueError(f"Initial model does not exist: {self.initial_model_path}")
        if not Path(self.baseline_model_path).is_file():
            raise ValueError(f"Baseline model does not exist: {self.baseline_model_path}")
        if not Path(self.teacher_dataset_dir).is_dir():
            raise ValueError(f"Teacher dataset directory does not exist: {self.teacher_dataset_dir}")
        positive_fields = (
            "total_games",
            "games_per_batch",
            "rollout_workers",
            "torch_threads_per_worker",
            "max_turns",
            "ppo_epochs",
            "minibatch_decisions",
            "teacher_batch_decisions",
            "checkpoint_every_games",
            "snapshot_every_games",
            "evaluation_every_games",
        )
        if any(getattr(self, name) < 1 for name in positive_fields):
            raise ValueError("Strategic PPO counts and intervals must be positive")
        if not 0.0 < self.clip_ratio < 1.0 or not 0.0 < self.value_clip_ratio < 1.0:
            raise ValueError("PPO clip ratios must be between 0 and 1")
        if not 0.0 < self.gamma <= 1.0 or not 0.0 <= self.gae_lambda <= 1.0:
            raise ValueError("gamma and gae_lambda are invalid")
        if not 0.0 <= self.min_learning_rate_ratio <= 1.0:
            raise ValueError("min_learning_rate_ratio must be between 0 and 1")
        if not 0.0 <= self.teacher_coefficient_end <= self.teacher_coefficient_start:
            raise ValueError("Teacher coefficients are invalid")
        if not 0.0 < self.teacher_decay_fraction <= 1.0:
            raise ValueError("teacher_decay_fraction must be between 0 and 1")
        if not 0.0 <= self.warmup_end_fraction < self.target_phase_start_fraction <= 1.0:
            raise ValueError("Opponent phase boundaries are invalid")
        for name, mix in (
            ("warmup", self.warmup_mix),
            ("main", self.main_mix),
            ("target", self.target_mix),
        ):
            mix.validate(name)
        if self.resume_path is not None and not Path(self.resume_path).is_file():
            raise ValueError(f"Resume checkpoint does not exist: {self.resume_path}")

    def phase_for_game(self, game_number: int) -> tuple[str, TrainingOpponentMix]:
        fraction = min(1.0, max(0.0, game_number / max(1, self.total_games)))
        if fraction < self.warmup_end_fraction:
            return "warmup", self.warmup_mix
        if fraction < self.target_phase_start_fraction:
            return "main", self.main_mix
        return "target", self.target_mix

    def teacher_coefficient(self, progress: float) -> float:
        normalized = min(1.0, max(0.0, progress / self.teacher_decay_fraction))
        return self.teacher_coefficient_start + (
            self.teacher_coefficient_end - self.teacher_coefficient_start
        ) * normalized

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
