from __future__ import annotations

import copy
import hashlib
import platform
import random
import shutil
import subprocess
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

from brandi_dog.agents.supervised_learning.model import torch
from brandi_dog.engine.engine import GameEngine

from .config import OpponentMix, PPOTrainingConfig
from .logging import RunLogger, wilson_interval
from .models import CentralValueNetwork, load_actor, save_actor_checkpoint
from .ppo import build_training_samples, ppo_update
from .rollout import collect_rollouts
from .types import GameSpec, GameTrajectory, OpponentSpec, PPOUpdateMetrics
from .value_encoding import CentralValueEncoder


class PPORankingTrainer:
    def __init__(self, config: PPOTrainingConfig) -> None:
        if torch is None:
            raise ImportError("PyTorch is required for PPO ranking training")
        config.validate()
        self.config = config
        self.output_dir = Path(config.output_dir)
        self.checkpoint_dir = self.output_dir / "checkpoints"
        self.snapshot_dir = self.output_dir / "snapshots"
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self.device = self._select_device(config.device)
        torch.manual_seed(config.seed)
        random.seed(config.seed)

        self.actor, self.feature_dim, self.hidden_dim, _ = load_actor(config.initial_model_path, self.device)
        if self.feature_dim != 270:
            raise ValueError(f"PPO ranking requires a V2 270-feature checkpoint, got {self.feature_dim}")
        self.anchor_actor = copy.deepcopy(self.actor).to(self.device)
        self.anchor_actor.eval()
        for parameter in self.anchor_actor.parameters():
            parameter.requires_grad_(False)

        probe_engine = GameEngine(seed=config.seed)
        probe_state = probe_engine.reset()
        self.critic_feature_dim = CentralValueEncoder().feature_dim(probe_engine, probe_state)
        self.critic = CentralValueNetwork(self.critic_feature_dim, hidden_dim=self.hidden_dim).to(self.device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=config.actor_learning_rate)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=config.critic_learning_rate)

        self.games_completed = 0
        self.update_number = 0
        self.evaluation_number = 0
        self.best_advanced_win_rate = -1.0
        self.best_checkpoint: str | None = None
        self.snapshots: list[Path] = sorted(self.snapshot_dir.glob("snapshot_games_*.pt"))
        self.started_at = time.monotonic()
        append_logs = False
        if config.resume_path:
            self._load_training_state(Path(config.resume_path))
            append_logs = True
        self.logger = RunLogger(self.output_dir, append=append_logs)
        self.logger.write_config(self._config_payload())

    def train(self) -> dict[str, Any]:
        print(
            f"PPO ranking training: games={self.config.total_games} batch={self.config.games_per_batch} "
            f"workers={self.config.rollout_workers} device={self.device}",
            flush=True,
        )
        if self.games_completed == 0 and self.config.evaluation_games > 0:
            print("Running game-zero held-out baseline evaluation", flush=True)
            self.evaluate(
                self.config.evaluation_games,
                final=False,
                policy_label="initial_actor",
            )
        while self.games_completed < self.config.total_games:
            batch_started = time.monotonic()
            batch_games = min(
                self.config.games_per_batch,
                self.config.total_games - self.games_completed,
            )
            specs = self._training_specs(batch_games)
            trajectories = collect_rollouts(specs, self.actor.state_dict(), self.config)
            usable = [
                trajectory
                for trajectory in trajectories
                if not (self.config.drop_capped_games and trajectory.capped)
            ]
            samples = build_training_samples(
                usable,
                self.critic,
                self.device,
                gamma=self.config.gamma,
                gae_lambda=self.config.gae_lambda,
            )
            self.games_completed += len(trajectories)
            self.update_number += 1
            progress = self.games_completed / self.config.total_games
            entropy_coef = self._linear_value(self.config.entropy_start, self.config.entropy_end, progress)
            anchor_coef = self._anchor_coefficient(progress)
            self._set_learning_rates(progress)

            if samples:
                update_metrics = ppo_update(
                    actor=self.actor,
                    critic=self.critic,
                    anchor_actor=self.anchor_actor,
                    actor_optimizer=self.actor_optimizer,
                    critic_optimizer=self.critic_optimizer,
                    samples=samples,
                    device=self.device,
                    epochs=self.config.ppo_epochs,
                    minibatch_size=self.config.minibatch_decisions,
                    clip_ratio=self.config.clip_ratio,
                    value_clip_ratio=self.config.value_clip_ratio,
                    entropy_coef=entropy_coef,
                    value_loss_coef=self.config.value_loss_coef,
                    max_grad_norm=self.config.max_grad_norm,
                    target_kl=self.config.target_kl,
                    anchor_kl_coef=anchor_coef,
                    seed=self.config.seed + self.update_number * 101,
                )
            else:
                update_metrics = _empty_update_metrics()

            elapsed = time.monotonic() - batch_started
            self.logger.log_training(
                self._training_log_payload(
                    trajectories,
                    update_metrics,
                    entropy_coef,
                    anchor_coef,
                    elapsed,
                )
            )
            self._print_batch(trajectories, update_metrics, elapsed)

            if self._crossed_interval(len(trajectories), self.config.snapshot_every_games):
                self._save_snapshot()
            if self._crossed_interval(len(trajectories), self.config.checkpoint_every_games):
                self._save_checkpoint("periodic")
            if self.config.evaluation_games > 0 and self._crossed_interval(
                len(trajectories), self.config.evaluation_every_games
            ):
                self.evaluate(
                    self.config.evaluation_games,
                    final=False,
                    policy_label="current_actor",
                )

        final_actor = self._save_actor(self.checkpoint_dir / "actor_final.pt")
        final_results: dict[str, Any] = {}
        if self.config.final_evaluation_games:
            final_results["final_actor"] = self.evaluate(
                self.config.final_evaluation_games,
                final=True,
                policy_label="final_actor",
                actor_path=final_actor,
                seed_offset=self.config.final_evaluation_seed_offset,
            )
            best_path = Path(self.best_checkpoint) if self.best_checkpoint else None
            if best_path is not None and best_path.is_file():
                final_state = {
                    key: value.detach().clone()
                    for key, value in self.actor.state_dict().items()
                }
                best_payload = torch.load(best_path, map_location=self.device)
                self.actor.load_state_dict(best_payload["model_state"])
                final_results["best_validation_actor"] = self.evaluate(
                    self.config.final_evaluation_games,
                    final=True,
                    policy_label="best_validation_actor",
                    actor_path=best_path,
                    seed_offset=self.config.final_evaluation_seed_offset,
                )
                self.actor.load_state_dict(final_state)
        self._save_training_state(self.checkpoint_dir / "trainer_final.pt")
        summary = {
            "games_completed": self.games_completed,
            "updates": self.update_number,
            "final_actor_checkpoint": str(final_actor),
            "best_advanced_checkpoint": self.best_checkpoint,
            "best_advanced_validation_win_rate": self.best_advanced_win_rate,
            "final_evaluations": final_results,
            "elapsed_seconds": time.monotonic() - self.started_at,
        }
        self.logger.write_summary(summary)
        print(f"Training complete. Final actor: {final_actor}", flush=True)
        return summary

    def evaluate(
        self,
        games: int,
        final: bool = False,
        policy_label: str = "current_actor",
        actor_path: Path | None = None,
        seed_offset: int | None = None,
    ) -> dict[str, dict[str, Any]]:
        if games <= 0:
            return {}
        self.evaluation_number += 1
        opponents = {
            "advanced": OpponentSpec(kind="advanced", style="balanced"),
            "ranking": OpponentSpec(kind="ranking", weights_path=self.config.initial_model_path),
        }
        results: dict[str, dict[str, Any]] = {}
        resolved_actor_path = actor_path or self._save_actor(self.checkpoint_dir / "actor_latest.pt")
        resolved_seed_offset = self.config.evaluation_seed_offset if seed_offset is None else seed_offset
        phase = "final_evaluation" if final else ("baseline" if self.games_completed == 0 else "validation")
        for opponent_name, opponent in opponents.items():
            specs = self._evaluation_specs(games, opponent, phase, resolved_seed_offset)
            trajectories = collect_rollouts(specs, self.actor.state_dict(), self.config)
            payload = self._evaluation_payload(
                opponent_name,
                trajectories,
                resolved_actor_path,
                phase,
                policy_label,
                resolved_seed_offset,
            )
            self.logger.log_evaluation(payload)
            self.logger.log_evaluation_games(
                self._evaluation_game_rows(opponent_name, trajectories, phase, policy_label)
            )
            results[opponent_name] = payload
            print(
                f"Evaluation {opponent_name}: win_rate={payload['win_rate']:.3f} "
                f"95% CI=[{payload['ci95_low']:.3f}, {payload['ci95_high']:.3f}] "
                f"games={games}",
                flush=True,
            )
            if not final and opponent_name == "advanced" and payload["win_rate"] > self.best_advanced_win_rate:
                self.best_advanced_win_rate = float(payload["win_rate"])
                best_path = self.checkpoint_dir / "actor_best_advanced.pt"
                shutil.copyfile(resolved_actor_path, best_path)
                self.best_checkpoint = str(best_path)
        return results

    def _training_specs(self, count: int) -> list[GameSpec]:
        specs: list[GameSpec] = []
        for offset in range(1, count + 1):
            game_number = self.games_completed + offset
            phase, mix = self.config.phase_for_game(game_number)
            rng = random.Random(self.config.seed + game_number * 104_729)
            opponent = self._sample_opponent(mix, rng)
            specs.append(
                GameSpec(
                    game_number=game_number,
                    seed=self.config.seed + game_number * 9_973,
                    rl_team="A" if game_number % 2 else "B",
                    phase=phase,
                    opponent=opponent,
                    greedy=False,
                    collect_decisions=True,
                )
            )
        return specs

    def _evaluation_specs(
        self,
        count: int,
        opponent: OpponentSpec,
        phase: str,
        seed_offset: int,
    ) -> list[GameSpec]:
        return [
            GameSpec(
                game_number=index + 1,
                seed=self.config.seed + seed_offset + index,
                rl_team="A" if index % 2 == 0 else "B",
                phase=phase,
                opponent=opponent,
                greedy=True,
                collect_decisions=False,
            )
            for index in range(count)
        ]

    def _sample_opponent(self, mix: OpponentMix, rng: random.Random) -> OpponentSpec:
        probabilities = {
            "advanced": mix.advanced,
            "ranking": mix.ranking,
            "variant": mix.variants,
            "snapshot": mix.snapshots,
        }
        if not self.snapshots and probabilities["snapshot"] > 0.0:
            probabilities["advanced"] += probabilities["snapshot"]
            probabilities["snapshot"] = 0.0
        draw = rng.random()
        cumulative = 0.0
        selected = "advanced"
        for name in ("advanced", "ranking", "variant", "snapshot"):
            cumulative += probabilities[name]
            if draw <= cumulative:
                selected = name
                break
        if selected == "ranking":
            return OpponentSpec(kind="ranking", weights_path=self.config.initial_model_path)
        if selected == "variant":
            return OpponentSpec(kind="variant", style=rng.choice(("aggressive", "defensive")))
        if selected == "snapshot":
            return OpponentSpec(kind="snapshot", weights_path=str(rng.choice(self.snapshots)))
        return OpponentSpec(kind="advanced", style="balanced")

    def _training_log_payload(
        self,
        trajectories: list[GameTrajectory],
        metrics: PPOUpdateMetrics,
        entropy_coef: float,
        anchor_coef: float,
        elapsed: float,
    ) -> dict[str, Any]:
        decisions = [decision for trajectory in trajectories for decision in trajectory.decisions]
        team_a = [trajectory for trajectory in trajectories if trajectory.rl_team == "A"]
        team_b = [trajectory for trajectory in trajectories if trajectory.rl_team == "B"]
        opponent_counts = Counter(trajectory.opponent_kind for trajectory in trajectories)
        phases = sorted({trajectory.phase for trajectory in trajectories})
        return {
            "update": self.update_number,
            "games_completed": self.games_completed,
            "batch_games": len(trajectories),
            "phase": "+".join(phases),
            "elapsed_seconds": elapsed,
            "games_per_second": len(trajectories) / max(elapsed, 1e-9),
            "decisions": len(decisions),
            "average_candidates": _mean([len(decision.candidate_features) for decision in decisions]),
            "batch_win_rate": _win_rate(trajectories),
            "team_a_win_rate": _win_rate(team_a),
            "team_b_win_rate": _win_rate(team_b),
            "average_game_length": _mean([trajectory.game_length for trajectory in trajectories]),
            **_gameplay_averages(trajectories),
            "capped_games": sum(trajectory.capped for trajectory in trajectories),
            "average_return": _mean([trajectory.total_reward for trajectory in trajectories]),
            "average_terminal_reward": _mean(
                [sum(decision.terminal_reward for decision in trajectory.decisions) for trajectory in trajectories]
            ),
            "average_shaping_reward": _mean(
                [sum(decision.shaping_reward for decision in trajectory.decisions) for trajectory in trajectories]
            ),
            "advanced_games": opponent_counts["advanced"],
            "ranking_games": opponent_counts["ranking"],
            "variant_games": opponent_counts["variant"],
            "snapshot_games": opponent_counts["snapshot"],
            **asdict(metrics),
            "actor_learning_rate": self.actor_optimizer.param_groups[0]["lr"],
            "critic_learning_rate": self.critic_optimizer.param_groups[0]["lr"],
            "entropy_coefficient": entropy_coef,
            "anchor_kl_coefficient": anchor_coef,
        }

    def _evaluation_payload(
        self,
        opponent_name: str,
        trajectories: list[GameTrajectory],
        actor_path: Path,
        phase: str,
        policy_label: str,
        seed_offset: int,
    ) -> dict[str, Any]:
        completed = [trajectory for trajectory in trajectories if not trajectory.capped]
        wins = sum(trajectory.won for trajectory in completed)
        games = len(trajectories)
        low, high = wilson_interval(wins, len(completed))
        team_a = [trajectory for trajectory in completed if trajectory.rl_team == "A"]
        team_b = [trajectory for trajectory in completed if trajectory.rl_team == "B"]
        return {
            "evaluation": self.evaluation_number,
            "games_completed": self.games_completed,
            "phase": phase,
            "policy": policy_label,
            "opponent": opponent_name,
            "games": games,
            "wins": wins,
            "losses": len(completed) - wins,
            "capped_games": games - len(completed),
            "win_rate": wins / max(1, len(completed)),
            "ci95_low": low,
            "ci95_high": high,
            "team_a_games": len(team_a),
            "team_a_win_rate": _win_rate(team_a),
            "team_b_games": len(team_b),
            "team_b_win_rate": _win_rate(team_b),
            "average_game_length": _mean([trajectory.game_length for trajectory in trajectories]),
            **_gameplay_averages(trajectories),
            "checkpoint": str(actor_path),
            "seed_offset": seed_offset,
        }

    def _evaluation_game_rows(
        self,
        opponent_name: str,
        trajectories: list[GameTrajectory],
        phase: str,
        policy_label: str,
    ) -> list[dict[str, Any]]:
        return [
            {
                "evaluation": self.evaluation_number,
                "games_completed": self.games_completed,
                "phase": phase,
                "policy": policy_label,
                "opponent": opponent_name,
                "game_index": index,
                "seed": trajectory.seed,
                "rl_team": trajectory.rl_team,
                "winner": trajectory.winner,
                "won": trajectory.won,
                "game_length": trajectory.game_length,
                "capped": trajectory.capped,
                "rl_captures": trajectory.rl_captures,
                "opponent_captures": trajectory.opponent_captures,
                "rl_discards": trajectory.rl_discards,
                "opponent_discards": trajectory.opponent_discards,
                "average_rl_safe_pawns": trajectory.average_rl_safe_pawns,
                "average_opponent_safe_pawns": trajectory.average_opponent_safe_pawns,
                "final_rl_safe_pawns": trajectory.final_rl_safe_pawns,
                "final_opponent_safe_pawns": trajectory.final_opponent_safe_pawns,
            }
            for index, trajectory in enumerate(trajectories, start=1)
        ]

    def _print_batch(self, trajectories: list[GameTrajectory], metrics: PPOUpdateMetrics, elapsed: float) -> None:
        decisions = sum(len(trajectory.decisions) for trajectory in trajectories)
        print(
            f"Update {self.update_number}: games={self.games_completed}/{self.config.total_games} "
            f"batch_win={_win_rate(trajectories):.3f} decisions={decisions} "
            f"policy_loss={metrics.policy_loss:.4f} value_loss={metrics.value_loss:.4f} "
            f"entropy={metrics.entropy:.4f} kl={metrics.approx_kl:.5f} "
            f"time={elapsed:.1f}s",
            flush=True,
        )

    def _save_snapshot(self) -> None:
        path = self.snapshot_dir / f"snapshot_games_{self.games_completed}.pt"
        self._save_actor(path)
        self.snapshots.append(path)
        self.snapshots = sorted(set(self.snapshots), key=lambda item: item.stat().st_mtime)
        while len(self.snapshots) > self.config.keep_snapshot_limit:
            oldest = self.snapshots.pop(0)
            if oldest.exists():
                oldest.unlink()

    def _save_checkpoint(self, label: str) -> None:
        self._save_actor(self.checkpoint_dir / f"actor_games_{self.games_completed}.pt")
        self._save_training_state(self.checkpoint_dir / f"trainer_{label}_latest.pt")

    def _save_actor(self, path: Path) -> Path:
        save_actor_checkpoint(
            path=path,
            actor=self.actor,
            feature_dim=self.feature_dim,
            hidden_dim=self.hidden_dim,
            games_completed=self.games_completed,
            update_number=self.update_number,
            source_checkpoint=self.config.initial_model_path,
        )
        return path

    def _save_training_state(self, path: Path) -> None:
        torch.save(
            {
                "actor_state": {key: value.detach().cpu() for key, value in self.actor.state_dict().items()},
                "critic_state": {key: value.detach().cpu() for key, value in self.critic.state_dict().items()},
                "actor_optimizer": self.actor_optimizer.state_dict(),
                "critic_optimizer": self.critic_optimizer.state_dict(),
                "games_completed": self.games_completed,
                "update_number": self.update_number,
                "evaluation_number": self.evaluation_number,
                "best_advanced_win_rate": self.best_advanced_win_rate,
                "best_checkpoint": self.best_checkpoint,
                "config": self.config.to_dict(),
            },
            path,
        )

    def _load_training_state(self, path: Path) -> None:
        payload = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(payload["actor_state"])
        self.critic.load_state_dict(payload["critic_state"])
        self.actor_optimizer.load_state_dict(payload["actor_optimizer"])
        self.critic_optimizer.load_state_dict(payload["critic_optimizer"])
        self.games_completed = int(payload.get("games_completed", 0))
        self.update_number = int(payload.get("update_number", 0))
        self.evaluation_number = int(payload.get("evaluation_number", 0))
        self.best_advanced_win_rate = float(payload.get("best_advanced_win_rate", -1.0))
        self.best_checkpoint = payload.get("best_checkpoint")

    def _config_payload(self) -> dict[str, Any]:
        return {
            **self.config.to_dict(),
            "resolved_device": str(self.device),
            "actor_feature_dim": self.feature_dim,
            "actor_hidden_dim": self.hidden_dim,
            "critic_feature_dim": self.critic_feature_dim,
            "algorithm": "shared-policy MAPPO-style PPO with centralized training and decentralized execution",
            "initial_model_sha256": _sha256_file(Path(self.config.initial_model_path)),
            "git_commit": _git_commit(),
            "python_version": sys.version,
            "torch_version": torch.__version__,
            "platform": platform.platform(),
            "command": sys.argv,
        }

    def _set_learning_rates(self, progress: float) -> None:
        ratio = max(self.config.min_learning_rate_ratio, 1.0 - progress)
        self.actor_optimizer.param_groups[0]["lr"] = self.config.actor_learning_rate * ratio
        self.critic_optimizer.param_groups[0]["lr"] = self.config.critic_learning_rate * ratio

    def _anchor_coefficient(self, progress: float) -> float:
        if self.config.anchor_kl_end_fraction <= 0.0 or progress >= self.config.anchor_kl_end_fraction:
            return 0.0
        return self.config.anchor_kl_start * (1.0 - progress / self.config.anchor_kl_end_fraction)

    def _crossed_interval(self, batch_games: int, interval: int) -> bool:
        previous = self.games_completed - batch_games
        return previous // interval < self.games_completed // interval

    @staticmethod
    def _linear_value(start: float, end: float, progress: float) -> float:
        return start + (end - start) * min(1.0, max(0.0, progress))

    @staticmethod
    def _select_device(device: str):
        if device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        requested = torch.device(device)
        if requested.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        return requested


def _win_rate(trajectories: list[GameTrajectory]) -> float:
    completed = [trajectory for trajectory in trajectories if not trajectory.capped]
    return sum(trajectory.won for trajectory in completed) / len(completed) if completed else 0.0


def _mean(values) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


def _gameplay_averages(trajectories: list[GameTrajectory]) -> dict[str, float]:
    return {
        "average_rl_captures": _mean(trajectory.rl_captures for trajectory in trajectories),
        "average_opponent_captures": _mean(trajectory.opponent_captures for trajectory in trajectories),
        "average_rl_discards": _mean(trajectory.rl_discards for trajectory in trajectories),
        "average_opponent_discards": _mean(trajectory.opponent_discards for trajectory in trajectories),
        "average_rl_safe_pawns": _mean(trajectory.average_rl_safe_pawns for trajectory in trajectories),
        "average_opponent_safe_pawns": _mean(
            trajectory.average_opponent_safe_pawns for trajectory in trajectories
        ),
        "average_final_rl_safe_pawns": _mean(trajectory.final_rl_safe_pawns for trajectory in trajectories),
        "average_final_opponent_safe_pawns": _mean(
            trajectory.final_opponent_safe_pawns for trajectory in trajectories
        ),
    }


def _empty_update_metrics() -> PPOUpdateMetrics:
    return PPOUpdateMetrics(
        policy_loss=0.0,
        value_loss=0.0,
        entropy=0.0,
        approx_kl=0.0,
        anchor_kl=0.0,
        clip_fraction=0.0,
        actor_grad_norm=0.0,
        critic_grad_norm=0.0,
        explained_variance=0.0,
        epochs_completed=0,
        minibatches=0,
        early_stopped=False,
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ("git", "rev-parse", "HEAD"),
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None
