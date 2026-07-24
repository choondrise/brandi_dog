from __future__ import annotations

import argparse
from typing import Iterable

from .config import OpponentMix, PPOTrainingConfig
from .trainer import PPORankingTrainer


def parse_mix(raw: str) -> OpponentMix:
    values = {"advanced": 0.0, "ranking": 0.0, "variants": 0.0, "snapshots": 0.0}
    aliases = {"variant": "variants", "snapshot": "snapshots"}
    for part in raw.split(","):
        if not part.strip():
            continue
        key, separator, value = part.partition("=")
        if not separator:
            raise argparse.ArgumentTypeError("Opponent mixes use name=value pairs separated by commas")
        key = aliases.get(key.strip(), key.strip())
        if key not in values:
            raise argparse.ArgumentTypeError(f"Unknown opponent type: {key}")
        try:
            values[key] = float(value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"Invalid probability for {key}: {value}") from exc
    mix = OpponentMix(**values)
    try:
        mix.validate("CLI")
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return mix


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fine-tune the existing V2 ranking model with shared-policy PPO.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--initial-model-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--total-games", type=int, default=150_000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume")

    parser.add_argument("--games-per-batch", type=int, default=128)
    parser.add_argument("--rollout-workers", type=int, default=1)
    parser.add_argument("--torch-threads-per-worker", type=int, default=1)
    parser.add_argument("--max-turns", type=int, default=1_000)
    parser.add_argument("--keep-capped-games", action="store_true")

    parser.add_argument("--actor-lr", type=float, default=3e-5)
    parser.add_argument("--critic-lr", type=float, default=1e-4)
    parser.add_argument("--min-lr-ratio", type=float, default=0.10)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--minibatch-decisions", type=int, default=2_048)
    parser.add_argument("--clip-ratio", type=float, default=0.10)
    parser.add_argument("--value-clip-ratio", type=float, default=0.20)
    parser.add_argument("--gamma", type=float, default=0.997)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--entropy-start", type=float, default=0.005)
    parser.add_argument("--entropy-end", type=float, default=0.001)
    parser.add_argument("--value-loss-coef", type=float, default=0.50)
    parser.add_argument("--max-grad-norm", type=float, default=0.50)
    parser.add_argument("--target-kl", type=float, default=0.01)
    parser.add_argument("--anchor-kl-start", type=float, default=0.01)
    parser.add_argument("--anchor-kl-end-fraction", type=float, default=0.20)

    parser.add_argument("--shaping-scale", type=float, default=0.15)
    parser.add_argument("--win-reward", type=float, default=1.0)
    parser.add_argument("--loss-reward", type=float, default=-1.0)
    parser.add_argument("--capped-reward", type=float, default=0.0)
    parser.add_argument("--swap-policy", choices=("heuristic", "advanced"), default="heuristic")

    parser.add_argument("--warmup-end-fraction", type=float, default=0.15)
    parser.add_argument("--target-phase-start-fraction", type=float, default=0.75)
    parser.add_argument(
        "--warmup-mix",
        type=parse_mix,
        default=parse_mix("advanced=0.70,ranking=0.20,variants=0.10,snapshots=0"),
    )
    parser.add_argument(
        "--main-mix",
        type=parse_mix,
        default=parse_mix("advanced=0.80,ranking=0.10,variants=0.05,snapshots=0.05"),
    )
    parser.add_argument(
        "--target-mix",
        type=parse_mix,
        default=parse_mix("advanced=0.90,ranking=0,variants=0,snapshots=0.10"),
    )

    parser.add_argument("--checkpoint-every-games", type=int, default=5_000)
    parser.add_argument("--snapshot-every-games", type=int, default=10_000)
    parser.add_argument("--evaluation-every-games", type=int, default=5_000)
    parser.add_argument("--evaluation-games", type=int, default=500)
    parser.add_argument("--final-evaluation-games", type=int, default=2_000)
    parser.add_argument("--evaluation-seed-offset", type=int, default=10_000_000)
    parser.add_argument("--final-evaluation-seed-offset", type=int, default=20_000_000)
    parser.add_argument("--keep-snapshot-limit", type=int, default=12)
    return parser


def config_from_args(args: argparse.Namespace) -> PPOTrainingConfig:
    return PPOTrainingConfig(
        initial_model_path=args.initial_model_path,
        output_dir=args.output_dir,
        total_games=args.total_games,
        seed=args.seed,
        device=args.device,
        games_per_batch=args.games_per_batch,
        rollout_workers=args.rollout_workers,
        torch_threads_per_worker=args.torch_threads_per_worker,
        max_turns=args.max_turns,
        drop_capped_games=not args.keep_capped_games,
        actor_learning_rate=args.actor_lr,
        critic_learning_rate=args.critic_lr,
        min_learning_rate_ratio=args.min_lr_ratio,
        ppo_epochs=args.ppo_epochs,
        minibatch_decisions=args.minibatch_decisions,
        clip_ratio=args.clip_ratio,
        value_clip_ratio=args.value_clip_ratio,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        entropy_start=args.entropy_start,
        entropy_end=args.entropy_end,
        value_loss_coef=args.value_loss_coef,
        max_grad_norm=args.max_grad_norm,
        target_kl=args.target_kl,
        anchor_kl_start=args.anchor_kl_start,
        anchor_kl_end_fraction=args.anchor_kl_end_fraction,
        shaping_scale=args.shaping_scale,
        win_reward=args.win_reward,
        loss_reward=args.loss_reward,
        capped_reward=args.capped_reward,
        warmup_end_fraction=args.warmup_end_fraction,
        target_phase_start_fraction=args.target_phase_start_fraction,
        warmup_mix=args.warmup_mix,
        main_mix=args.main_mix,
        target_mix=args.target_mix,
        swap_policy=args.swap_policy,
        checkpoint_every_games=args.checkpoint_every_games,
        snapshot_every_games=args.snapshot_every_games,
        evaluation_every_games=args.evaluation_every_games,
        evaluation_games=args.evaluation_games,
        final_evaluation_games=args.final_evaluation_games,
        evaluation_seed_offset=args.evaluation_seed_offset,
        final_evaluation_seed_offset=args.final_evaluation_seed_offset,
        keep_snapshot_limit=args.keep_snapshot_limit,
        resume_path=args.resume,
    )


def main(argv: Iterable[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    PPORankingTrainer(config_from_args(args)).train()


if __name__ == "__main__":
    main()
