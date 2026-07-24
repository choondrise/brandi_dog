from __future__ import annotations

import copy
import csv
import hashlib
import json
import platform
import random
import shutil
import subprocess
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

from brandi_dog.agents.ppo_ranking.logging import wilson_interval
from brandi_dog.agents.ppo_ranking.models import CentralValueNetwork, load_actor
from brandi_dog.agents.ppo_ranking.ppo import build_training_samples
from brandi_dog.agents.ppo_ranking.types import GameSpec, OpponentSpec
from brandi_dog.agents.ppo_ranking.value_encoding import CentralValueEncoder
from brandi_dog.agents.supervised_learning.model import torch
from brandi_dog.engine.engine import GameEngine

from .config import StrategicPPOConfig, TrainingOpponentMix
from .dataset import iter_teacher_samples
from .ppo import strategic_ppo_update
from .rollout import collect_strategic_rollouts
from .types import StrategicGameTrajectory, StrategicPPOUpdateMetrics


class StrategicPPOTrainer:
    def __init__(self, config: StrategicPPOConfig) -> None:
        if torch is None:
            raise ImportError("PyTorch is required for strategic PPO")
        config.validate()
        self.config = config
        self.output_dir = Path(config.output_dir)
        self.checkpoint_dir = self.output_dir / "checkpoints"
        self.snapshot_dir = self.output_dir / "snapshots"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self.device = _select_device(config.device)
        torch.manual_seed(config.seed)
        random.seed(config.seed)

        self.actor, self.feature_dim, self.hidden_dim, _ = load_actor(config.initial_model_path, self.device)
        if self.feature_dim != 270:
            raise ValueError(f"Strategic PPO requires V2 270-feature weights, got {self.feature_dim}")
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
        self.teacher_samples = list(iter_teacher_samples(config.teacher_dataset_dir))
        if not self.teacher_samples:
            raise ValueError("Teacher dataset has no samples")

        self.games_completed = 0
        self.update_number = 0
        self.evaluation_number = 0
        self.best_advanced_win_rate = -1.0
        self.best_checkpoint: str | None = None
        self.snapshots = sorted(self.snapshot_dir.glob("snapshot_games_*.pt"))
        self.started_at = time.monotonic()
        append = False
        if config.resume_path:
            self._load_training_state(Path(config.resume_path))
            append = True
        self.training_log = self.output_dir / "training_metrics.csv"
        self.evaluation_log = self.output_dir / "evaluation_metrics.csv"
        self.evaluation_games_log = self.output_dir / "evaluation_games.csv"
        _initialize_csv(self.training_log, _TRAINING_FIELDS, append)
        _initialize_csv(self.evaluation_log, _EVALUATION_FIELDS, append)
        _initialize_csv(self.evaluation_games_log, _EVALUATION_GAME_FIELDS, append)
        (self.output_dir / "run_config.json").write_text(
            json.dumps(self._config_payload(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    def train(self) -> dict[str, Any]:
        print(
            f"Strategic search PPO: games={self.config.total_games} batch={self.config.games_per_batch} "
            f"workers={self.config.rollout_workers} device={self.device} teacher={len(self.teacher_samples)}",
            flush=True,
        )
        if self.games_completed == 0 and self.config.evaluation_games:
            self.evaluate(self.config.evaluation_games, phase="baseline", policy="distilled_initial")

        while self.games_completed < self.config.total_games:
            batch_started = time.monotonic()
            batch_size = min(self.config.games_per_batch, self.config.total_games - self.games_completed)
            specs = self._training_specs(batch_size)
            trajectories = collect_strategic_rollouts(specs, self.actor.state_dict(), self.config)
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
            self._set_learning_rates(progress)
            entropy = _linear(self.config.entropy_start, self.config.entropy_end, progress)
            anchor = self._anchor_coefficient(progress)
            teacher = self.config.teacher_coefficient(progress)
            if samples:
                metrics = strategic_ppo_update(
                    actor=self.actor,
                    critic=self.critic,
                    anchor_actor=self.anchor_actor,
                    actor_optimizer=self.actor_optimizer,
                    critic_optimizer=self.critic_optimizer,
                    samples=samples,
                    teacher_samples=self.teacher_samples,
                    device=self.device,
                    epochs=self.config.ppo_epochs,
                    minibatch_size=self.config.minibatch_decisions,
                    teacher_batch_size=self.config.teacher_batch_decisions,
                    clip_ratio=self.config.clip_ratio,
                    value_clip_ratio=self.config.value_clip_ratio,
                    entropy_coefficient=entropy,
                    value_loss_coefficient=self.config.value_loss_coefficient,
                    teacher_coefficient=teacher,
                    max_grad_norm=self.config.max_grad_norm,
                    target_kl=self.config.target_kl,
                    anchor_kl_coefficient=anchor,
                    seed=self.config.seed + self.update_number * 101,
                )
            else:
                metrics = _empty_metrics()

            elapsed = time.monotonic() - batch_started
            row = self._training_row(trajectories, metrics, elapsed, entropy, anchor, teacher)
            _append_csv(self.training_log, _TRAINING_FIELDS, row)
            print(
                f"Update {self.update_number}: games={self.games_completed}/{self.config.total_games} "
                f"win={row['batch_win_rate']:.3f} decisions={row['decisions']} "
                f"policy={metrics.policy_loss:.4f} teacher={metrics.teacher_loss:.4f} "
                f"teacher_agree={metrics.teacher_top1_agreement:.3f} time={elapsed:.1f}s",
                flush=True,
            )

            if self._crossed_interval(len(trajectories), self.config.snapshot_every_games):
                self._save_snapshot()
            if self._crossed_interval(len(trajectories), self.config.checkpoint_every_games):
                self._save_training_state(self.checkpoint_dir / "trainer_latest.pt")
                self._save_actor(self.checkpoint_dir / f"actor_games_{self.games_completed}.pt")
            if self.config.evaluation_games and self._crossed_interval(
                len(trajectories), self.config.evaluation_every_games
            ):
                self.evaluate(self.config.evaluation_games, phase="validation", policy="current_actor")

        final_actor = self._save_actor(self.checkpoint_dir / "actor_final.pt")
        final_evaluations = {}
        if self.config.final_evaluation_games:
            final_evaluations = self.evaluate(
                self.config.final_evaluation_games,
                phase="final",
                policy="final_actor",
                seed_offset=self.config.final_evaluation_seed_offset,
            )
        self._save_training_state(self.checkpoint_dir / "trainer_final.pt")
        summary = {
            "games_completed": self.games_completed,
            "updates": self.update_number,
            "final_actor": str(final_actor),
            "best_advanced_checkpoint": self.best_checkpoint,
            "best_advanced_win_rate": self.best_advanced_win_rate,
            "final_evaluations": final_evaluations,
            "elapsed_seconds": time.monotonic() - self.started_at,
        }
        (self.output_dir / "run_summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return summary

    def evaluate(
        self,
        games: int,
        phase: str,
        policy: str,
        seed_offset: int | None = None,
    ) -> dict[str, dict[str, Any]]:
        self.evaluation_number += 1
        offset = self.config.evaluation_seed_offset if seed_offset is None else seed_offset
        opponents = {
            "advanced": OpponentSpec(kind="advanced"),
            "ranking": OpponentSpec(kind="ranking", weights_path=self.config.baseline_model_path),
        }
        results = {}
        actor_path = self._save_actor(self.checkpoint_dir / "actor_latest.pt")
        for name, opponent in opponents.items():
            specs = [
                GameSpec(
                    game_number=index + 1,
                    seed=self.config.seed + offset + index,
                    rl_team="A" if index % 2 == 0 else "B",
                    phase=phase,
                    opponent=opponent,
                    greedy=True,
                    collect_decisions=False,
                )
                for index in range(games)
            ]
            trajectories = collect_strategic_rollouts(specs, self.actor.state_dict(), self.config)
            completed = [trajectory for trajectory in trajectories if not trajectory.capped]
            wins = sum(trajectory.won for trajectory in completed)
            team_a = [trajectory for trajectory in completed if trajectory.rl_team == "A"]
            team_b = [trajectory for trajectory in completed if trajectory.rl_team == "B"]
            low, high = wilson_interval(wins, len(completed))
            payload = {
                "evaluation": self.evaluation_number,
                "games_completed": self.games_completed,
                "phase": phase,
                "policy": policy,
                "opponent": name,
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
                "average_game_length": _mean(trajectory.game_length for trajectory in trajectories),
                **_gameplay_averages(trajectories),
                "checkpoint": str(actor_path),
                "seed_offset": offset,
            }
            _append_csv(self.evaluation_log, _EVALUATION_FIELDS, payload)
            _append_evaluation_games(
                self.evaluation_games_log,
                self.evaluation_number,
                self.games_completed,
                phase,
                policy,
                name,
                trajectories,
            )
            results[name] = payload
            print(
                f"Evaluation {name}: win_rate={payload['win_rate']:.3f} "
                f"95% CI=[{low:.3f}, {high:.3f}] games={games}",
                flush=True,
            )
            if phase == "validation" and name == "advanced" and payload["win_rate"] > self.best_advanced_win_rate:
                self.best_advanced_win_rate = float(payload["win_rate"])
                best = self.checkpoint_dir / "actor_best_advanced.pt"
                shutil.copyfile(actor_path, best)
                self.best_checkpoint = str(best)
        return results

    def _training_specs(self, count: int) -> list[GameSpec]:
        specs = []
        for offset in range(1, count + 1):
            game_number = self.games_completed + offset
            phase, mix = self.config.phase_for_game(game_number)
            rng = random.Random(self.config.seed + game_number * 104_729)
            specs.append(
                GameSpec(
                    game_number=game_number,
                    seed=self.config.seed + game_number * 9_973,
                    rl_team="A" if game_number % 2 else "B",
                    phase=phase,
                    opponent=self._sample_opponent(mix, rng),
                    greedy=False,
                    collect_decisions=True,
                )
            )
        return specs

    def _sample_opponent(self, mix: TrainingOpponentMix, rng: random.Random) -> OpponentSpec:
        snapshot_probability = mix.snapshots if self.snapshots else 0.0
        advanced_probability = mix.advanced + (mix.snapshots if not self.snapshots else 0.0)
        draw = rng.random()
        if draw < advanced_probability:
            return OpponentSpec(kind="advanced")
        if draw < advanced_probability + mix.ranking:
            return OpponentSpec(kind="ranking", weights_path=self.config.baseline_model_path)
        if snapshot_probability:
            return OpponentSpec(kind="snapshot", weights_path=str(rng.choice(self.snapshots)))
        return OpponentSpec(kind="advanced")

    def _training_row(
        self,
        trajectories: list[StrategicGameTrajectory],
        metrics: StrategicPPOUpdateMetrics,
        elapsed: float,
        entropy: float,
        anchor: float,
        teacher: float,
    ) -> dict[str, Any]:
        decisions = [decision for trajectory in trajectories for decision in trajectory.decisions]
        opponent_counts = Counter(trajectory.opponent_kind for trajectory in trajectories)
        components = {
            name: _mean(trajectory.reward_components.get(name, 0.0) for trajectory in trajectories)
            for name in ("safe_pawns", "active_pawns", "safe_depth", "safe_ready", "track_quality")
        }
        return {
            "update": self.update_number,
            "games_completed": self.games_completed,
            "batch_games": len(trajectories),
            "phase": "+".join(sorted({trajectory.phase for trajectory in trajectories})),
            "elapsed_seconds": elapsed,
            "games_per_second": len(trajectories) / max(elapsed, 1e-9),
            "decisions": len(decisions),
            "average_candidates": _mean(len(decision.candidate_features) for decision in decisions),
            "batch_win_rate": _win_rate(trajectories),
            "average_game_length": _mean(trajectory.game_length for trajectory in trajectories),
            **_gameplay_averages(trajectories),
            "average_return": _mean(trajectory.total_reward for trajectory in trajectories),
            "average_terminal_reward": _mean(
                sum(decision.terminal_reward for decision in trajectory.decisions) for trajectory in trajectories
            ),
            "average_shaping_reward": _mean(
                sum(decision.shaping_reward for decision in trajectory.decisions) for trajectory in trajectories
            ),
            "safe_pawn_delta": components["safe_pawns"],
            "active_pawn_delta": components["active_pawns"],
            "safe_depth_delta": components["safe_depth"],
            "safe_ready_delta": components["safe_ready"],
            "track_quality_delta": components["track_quality"],
            "advanced_games": opponent_counts["advanced"],
            "ranking_games": opponent_counts["ranking"],
            "snapshot_games": opponent_counts["snapshot"],
            **asdict(metrics),
            "actor_learning_rate": self.actor_optimizer.param_groups[0]["lr"],
            "critic_learning_rate": self.critic_optimizer.param_groups[0]["lr"],
            "entropy_coefficient": entropy,
            "anchor_kl_coefficient": anchor,
            "teacher_coefficient": teacher,
        }

    def _save_actor(self, path: Path) -> Path:
        torch.save(
            {
                "model_state": {key: value.detach().cpu() for key, value in self.actor.state_dict().items()},
                "state_dim": 0,
                "action_dim": self.feature_dim,
                "hidden_dim": self.hidden_dim,
                "format": "strategic_search_rl_ppo",
                "encoder": "v2",
                "games_completed": self.games_completed,
                "ppo_update": self.update_number,
                "source_checkpoint": self.config.initial_model_path,
            },
            path,
        )
        return path

    def _save_snapshot(self) -> None:
        path = self._save_actor(self.snapshot_dir / f"snapshot_games_{self.games_completed}.pt")
        self.snapshots.append(path)
        self.snapshots = sorted(set(self.snapshots), key=lambda item: item.stat().st_mtime)
        while len(self.snapshots) > self.config.keep_snapshot_limit:
            oldest = self.snapshots.pop(0)
            oldest.unlink(missing_ok=True)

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
        payload = torch.load(path, map_location=self.device, weights_only=False)
        self.actor.load_state_dict(payload["actor_state"])
        self.critic.load_state_dict(payload["critic_state"])
        self.actor_optimizer.load_state_dict(payload["actor_optimizer"])
        self.critic_optimizer.load_state_dict(payload["critic_optimizer"])
        self.games_completed = int(payload.get("games_completed", 0))
        self.update_number = int(payload.get("update_number", 0))
        self.evaluation_number = int(payload.get("evaluation_number", 0))
        self.best_advanced_win_rate = float(payload.get("best_advanced_win_rate", -1.0))
        self.best_checkpoint = payload.get("best_checkpoint")

    def _set_learning_rates(self, progress: float) -> None:
        ratio = max(self.config.min_learning_rate_ratio, 1.0 - progress)
        self.actor_optimizer.param_groups[0]["lr"] = self.config.actor_learning_rate * ratio
        self.critic_optimizer.param_groups[0]["lr"] = self.config.critic_learning_rate * ratio

    def _anchor_coefficient(self, progress: float) -> float:
        if progress >= self.config.anchor_kl_end_fraction or self.config.anchor_kl_end_fraction <= 0.0:
            return 0.0
        return self.config.anchor_kl_start * (1.0 - progress / self.config.anchor_kl_end_fraction)

    def _crossed_interval(self, batch_games: int, interval: int) -> bool:
        previous = self.games_completed - batch_games
        return previous // interval < self.games_completed // interval

    def _config_payload(self) -> dict[str, Any]:
        return {
            **self.config.to_dict(),
            "resolved_device": str(self.device),
            "teacher_samples": len(self.teacher_samples),
            "feature_dim": self.feature_dim,
            "critic_feature_dim": self.critic_feature_dim,
            "algorithm": "belief-search distillation plus shared-policy PPO",
            "initial_model_sha256": _sha256(Path(self.config.initial_model_path)),
            "baseline_model_sha256": _sha256(Path(self.config.baseline_model_path)),
            "git_commit": _git_commit(),
            "python_version": sys.version,
            "torch_version": torch.__version__,
            "platform": platform.platform(),
            "command": sys.argv,
        }


def _gameplay_averages(trajectories: Iterable[StrategicGameTrajectory]) -> dict[str, float]:
    values = list(trajectories)
    return {
        "average_rl_captures": _mean(item.rl_captures for item in values),
        "average_opponent_captures": _mean(item.opponent_captures for item in values),
        "average_rl_discards": _mean(item.rl_discards for item in values),
        "average_opponent_discards": _mean(item.opponent_discards for item in values),
        "average_rl_safe_pawns": _mean(item.average_rl_safe_pawns for item in values),
        "average_opponent_safe_pawns": _mean(item.average_opponent_safe_pawns for item in values),
        "average_final_rl_safe_pawns": _mean(item.final_rl_safe_pawns for item in values),
        "average_final_opponent_safe_pawns": _mean(item.final_opponent_safe_pawns for item in values),
    }


def _win_rate(trajectories: Iterable[StrategicGameTrajectory]) -> float:
    completed = [trajectory for trajectory in trajectories if not trajectory.capped]
    return sum(trajectory.won for trajectory in completed) / len(completed) if completed else 0.0


def _empty_metrics() -> StrategicPPOUpdateMetrics:
    return StrategicPPOUpdateMetrics(
        policy_loss=0.0,
        value_loss=0.0,
        teacher_loss=0.0,
        teacher_kl=0.0,
        teacher_top1_agreement=0.0,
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


def _initialize_csv(path: Path, fields: tuple[str, ...], append: bool) -> None:
    if append and path.exists() and path.stat().st_size:
        return
    with path.open("w", newline="", encoding="utf-8") as output:
        csv.DictWriter(output, fieldnames=fields).writeheader()


def _append_csv(path: Path, fields: tuple[str, ...], payload: dict[str, Any]) -> None:
    with path.open("a", newline="", encoding="utf-8") as output:
        csv.DictWriter(output, fieldnames=fields).writerow({field: payload.get(field, "") for field in fields})


def _append_evaluation_games(
    path: Path,
    evaluation: int,
    games_completed: int,
    phase: str,
    policy: str,
    opponent: str,
    trajectories: list[StrategicGameTrajectory],
) -> None:
    with path.open("a", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=_EVALUATION_GAME_FIELDS)
        for index, trajectory in enumerate(trajectories, start=1):
            writer.writerow(
                {
                    "evaluation": evaluation,
                    "games_completed": games_completed,
                    "phase": phase,
                    "policy": policy,
                    "opponent": opponent,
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
                    "final_rl_safe_pawns": trajectory.final_rl_safe_pawns,
                    "final_opponent_safe_pawns": trajectory.final_opponent_safe_pawns,
                }
            )


def _mean(values: Iterable[float]) -> float:
    items = list(values)
    return sum(items) / len(items) if items else 0.0


def _linear(start: float, end: float, progress: float) -> float:
    return start + (end - start) * min(1.0, max(0.0, progress))


def _select_device(device: str):
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    selected = torch.device(device)
    if selected.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return selected


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit() -> str | None:
    try:
        return subprocess.check_output(("git", "rev-parse", "HEAD"), text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.SubprocessError):
        return None


_TRAINING_FIELDS = (
    "update", "games_completed", "batch_games", "phase", "elapsed_seconds", "games_per_second",
    "decisions", "average_candidates", "batch_win_rate", "average_game_length", "average_rl_captures",
    "average_opponent_captures", "average_rl_discards", "average_opponent_discards", "average_rl_safe_pawns",
    "average_opponent_safe_pawns", "average_final_rl_safe_pawns", "average_final_opponent_safe_pawns",
    "average_return", "average_terminal_reward", "average_shaping_reward", "safe_pawn_delta",
    "active_pawn_delta", "safe_depth_delta", "safe_ready_delta", "track_quality_delta", "advanced_games",
    "ranking_games", "snapshot_games", "policy_loss", "value_loss", "teacher_loss", "teacher_kl",
    "teacher_top1_agreement", "entropy", "approx_kl", "anchor_kl", "clip_fraction", "actor_grad_norm",
    "critic_grad_norm", "explained_variance", "epochs_completed", "minibatches", "early_stopped",
    "actor_learning_rate", "critic_learning_rate", "entropy_coefficient", "anchor_kl_coefficient",
    "teacher_coefficient",
)

_EVALUATION_FIELDS = (
    "evaluation", "games_completed", "phase", "policy", "opponent", "games", "wins", "losses",
    "capped_games", "win_rate", "ci95_low", "ci95_high", "team_a_games", "team_a_win_rate",
    "team_b_games", "team_b_win_rate", "average_game_length", "average_rl_captures",
    "average_opponent_captures", "average_rl_discards", "average_opponent_discards", "average_rl_safe_pawns",
    "average_opponent_safe_pawns", "average_final_rl_safe_pawns", "average_final_opponent_safe_pawns",
    "checkpoint", "seed_offset",
)

_EVALUATION_GAME_FIELDS = (
    "evaluation", "games_completed", "phase", "policy", "opponent", "game_index", "seed", "rl_team",
    "winner", "won", "game_length", "capped", "rl_captures", "opponent_captures", "rl_discards",
    "opponent_discards", "final_rl_safe_pawns", "final_opponent_safe_pawns",
)
