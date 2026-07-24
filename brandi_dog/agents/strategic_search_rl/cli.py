from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

from .config import (
    DistillationConfig,
    RolloutPolicyMix,
    SearchConfig,
    StrategicPPOConfig,
    TeacherDatasetConfig,
)
from .dataset import TeacherDatasetBuilder
from .distill import StrategicDistiller
from .trainer import StrategicPPOTrainer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a fast Brandi Dog policy from strategic belief search and PPO.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    teacher = subparsers.add_parser("teacher", help="Generate resumable belief-search teacher shards")
    _add_teacher_arguments(teacher)

    distill = subparsers.add_parser("distill", help="Distill soft teacher distributions into ranking weights")
    _add_distillation_arguments(distill)

    ppo = subparsers.add_parser("ppo", help="Fine-tune distilled weights with strategic PPO")
    _add_ppo_arguments(ppo)

    pipeline = subparsers.add_parser("pipeline", help="Run teacher generation, distillation, and PPO in order")
    pipeline.add_argument("--original-model", required=True)
    pipeline.add_argument("--work-dir", required=True)
    pipeline.add_argument("--teacher-states", type=int, default=20_000)
    pipeline.add_argument("--distillation-epochs", type=int, default=20)
    pipeline.add_argument("--ppo-games", type=int, default=150_000)
    pipeline.add_argument("--rollout-workers", type=int, default=1)
    pipeline.add_argument("--seed", type=int, default=1)
    pipeline.add_argument("--device", default="auto")
    pipeline.add_argument("--snapshot", action="append", default=[])
    pipeline.add_argument("--final-evaluation-games", type=int, default=5_000)
    return parser


def main(argv: Iterable[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "teacher":
        summary = TeacherDatasetBuilder(_teacher_config(args)).build()
    elif args.command == "distill":
        summary = StrategicDistiller(_distillation_config(args)).train()
    elif args.command == "ppo":
        summary = StrategicPPOTrainer(_ppo_config(args)).train()
    else:
        summary = _run_pipeline(args)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


def _add_teacher_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--initial-model", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--states", type=int, default=20_000)
    parser.add_argument("--natural-fraction", type=float, default=0.80)
    parser.add_argument("--shard-size", type=int, default=256)
    parser.add_argument("--max-games", type=int, default=50_000)
    parser.add_argument("--max-turns", type=int, default=1_000)
    parser.add_argument("--frontier-size", type=int, default=6)
    parser.add_argument("--determinizations", type=int, default=4)
    parser.add_argument("--maximum-determinizations", type=int, default=8)
    parser.add_argument("--teacher-temperature", type=float, default=0.20)
    parser.add_argument("--advanced-rollout-probability", type=float, default=0.50)
    parser.add_argument("--ranking-rollout-probability", type=float, default=0.25)
    parser.add_argument("--snapshot-rollout-probability", type=float, default=0.25)
    parser.add_argument("--snapshot", action="append", default=[])
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="auto")


def _add_distillation_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--initial-model", required=True)
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-decisions", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--validation-fraction", type=float, default=0.10)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="auto")


def _add_ppo_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--initial-model", required=True, help="Distilled V2 checkpoint")
    parser.add_argument("--baseline-model", required=True, help="Original ranking_model_v2 checkpoint")
    parser.add_argument("--teacher-dataset", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--total-games", type=int, default=150_000)
    parser.add_argument("--games-per-batch", type=int, default=128)
    parser.add_argument("--rollout-workers", type=int, default=1)
    parser.add_argument("--torch-threads-per-worker", type=int, default=1)
    parser.add_argument("--actor-learning-rate", type=float, default=3e-5)
    parser.add_argument("--critic-learning-rate", type=float, default=1e-4)
    parser.add_argument("--teacher-coefficient-start", type=float, default=0.05)
    parser.add_argument("--teacher-coefficient-end", type=float, default=0.005)
    parser.add_argument("--teacher-decay-fraction", type=float, default=0.75)
    parser.add_argument("--shaping-scale", type=float, default=0.15)
    parser.add_argument("--evaluation-every-games", type=int, default=5_000)
    parser.add_argument("--evaluation-games", type=int, default=500)
    parser.add_argument("--final-evaluation-games", type=int, default=5_000)
    parser.add_argument("--checkpoint-every-games", type=int, default=5_000)
    parser.add_argument("--snapshot-every-games", type=int, default=10_000)
    parser.add_argument("--resume")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="auto")


def _teacher_config(args: argparse.Namespace) -> TeacherDatasetConfig:
    mix = RolloutPolicyMix(
        advanced=args.advanced_rollout_probability,
        ranking=args.ranking_rollout_probability,
        snapshots=args.snapshot_rollout_probability,
    )
    return TeacherDatasetConfig(
        initial_model_path=args.initial_model,
        output_dir=args.output_dir,
        target_states=args.states,
        natural_fraction=args.natural_fraction,
        shard_size=args.shard_size,
        seed=args.seed,
        max_games=args.max_games,
        max_turns_per_game=args.max_turns,
        device=args.device,
        snapshot_paths=tuple(args.snapshot),
        search=SearchConfig(
            frontier_size=args.frontier_size,
            initial_determinizations=args.determinizations,
            maximum_determinizations=args.maximum_determinizations,
            score_temperature=args.teacher_temperature,
            rollout_mix=mix,
        ),
    )


def _distillation_config(args: argparse.Namespace) -> DistillationConfig:
    return DistillationConfig(
        initial_model_path=args.initial_model,
        dataset_dir=args.dataset_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_decisions=args.batch_decisions,
        learning_rate=args.learning_rate,
        validation_fraction=args.validation_fraction,
        weight_decay=args.weight_decay,
        seed=args.seed,
        device=args.device,
    )


def _ppo_config(args: argparse.Namespace) -> StrategicPPOConfig:
    return StrategicPPOConfig(
        initial_model_path=args.initial_model,
        baseline_model_path=args.baseline_model,
        teacher_dataset_dir=args.teacher_dataset,
        output_dir=args.output_dir,
        total_games=args.total_games,
        games_per_batch=args.games_per_batch,
        rollout_workers=args.rollout_workers,
        torch_threads_per_worker=args.torch_threads_per_worker,
        actor_learning_rate=args.actor_learning_rate,
        critic_learning_rate=args.critic_learning_rate,
        teacher_coefficient_start=args.teacher_coefficient_start,
        teacher_coefficient_end=args.teacher_coefficient_end,
        teacher_decay_fraction=args.teacher_decay_fraction,
        shaping_scale=args.shaping_scale,
        evaluation_every_games=args.evaluation_every_games,
        evaluation_games=args.evaluation_games,
        final_evaluation_games=args.final_evaluation_games,
        checkpoint_every_games=args.checkpoint_every_games,
        snapshot_every_games=args.snapshot_every_games,
        resume_path=args.resume,
        seed=args.seed,
        device=args.device,
    )


def _run_pipeline(args: argparse.Namespace) -> dict:
    root = Path(args.work_dir)
    teacher_dir = root / "teacher"
    distillation_dir = root / "distillation"
    ppo_dir = root / "ppo"
    teacher_summary = TeacherDatasetBuilder(
        TeacherDatasetConfig(
            initial_model_path=args.original_model,
            output_dir=str(teacher_dir),
            target_states=args.teacher_states,
            seed=args.seed,
            device=args.device,
            snapshot_paths=tuple(args.snapshot),
        )
    ).build()
    distillation_summary = StrategicDistiller(
        DistillationConfig(
            initial_model_path=args.original_model,
            dataset_dir=str(teacher_dir),
            output_dir=str(distillation_dir),
            epochs=args.distillation_epochs,
            seed=args.seed,
            device=args.device,
        )
    ).train()
    ppo_summary = StrategicPPOTrainer(
        StrategicPPOConfig(
            initial_model_path=distillation_summary["best_checkpoint"],
            baseline_model_path=args.original_model,
            teacher_dataset_dir=str(teacher_dir),
            output_dir=str(ppo_dir),
            total_games=args.ppo_games,
            rollout_workers=args.rollout_workers,
            final_evaluation_games=args.final_evaluation_games,
            seed=args.seed,
            device=args.device,
        )
    ).train()
    return {
        "teacher": teacher_summary,
        "distillation": distillation_summary,
        "ppo": ppo_summary,
    }
