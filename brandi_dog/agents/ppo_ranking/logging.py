from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Iterable


TRAINING_FIELDS = (
    "update",
    "games_completed",
    "batch_games",
    "phase",
    "elapsed_seconds",
    "games_per_second",
    "decisions",
    "average_candidates",
    "batch_win_rate",
    "team_a_win_rate",
    "team_b_win_rate",
    "average_game_length",
    "average_rl_captures",
    "average_opponent_captures",
    "average_rl_discards",
    "average_opponent_discards",
    "average_rl_safe_pawns",
    "average_opponent_safe_pawns",
    "average_final_rl_safe_pawns",
    "average_final_opponent_safe_pawns",
    "capped_games",
    "average_return",
    "average_terminal_reward",
    "average_shaping_reward",
    "advanced_games",
    "ranking_games",
    "variant_games",
    "snapshot_games",
    "policy_loss",
    "value_loss",
    "entropy",
    "approx_kl",
    "anchor_kl",
    "clip_fraction",
    "explained_variance",
    "actor_grad_norm",
    "critic_grad_norm",
    "actor_learning_rate",
    "critic_learning_rate",
    "entropy_coefficient",
    "anchor_kl_coefficient",
    "epochs_completed",
    "minibatches",
    "early_stopped",
)

EVALUATION_FIELDS = (
    "evaluation",
    "games_completed",
    "phase",
    "policy",
    "opponent",
    "games",
    "wins",
    "losses",
    "capped_games",
    "win_rate",
    "ci95_low",
    "ci95_high",
    "team_a_games",
    "team_a_win_rate",
    "team_b_games",
    "team_b_win_rate",
    "average_game_length",
    "average_rl_captures",
    "average_opponent_captures",
    "average_rl_discards",
    "average_opponent_discards",
    "average_rl_safe_pawns",
    "average_opponent_safe_pawns",
    "average_final_rl_safe_pawns",
    "average_final_opponent_safe_pawns",
    "checkpoint",
    "seed_offset",
)

EVALUATION_GAME_FIELDS = (
    "evaluation",
    "games_completed",
    "phase",
    "policy",
    "opponent",
    "game_index",
    "seed",
    "rl_team",
    "winner",
    "won",
    "game_length",
    "capped",
    "rl_captures",
    "opponent_captures",
    "rl_discards",
    "opponent_discards",
    "average_rl_safe_pawns",
    "average_opponent_safe_pawns",
    "final_rl_safe_pawns",
    "final_opponent_safe_pawns",
)


class RunLogger:
    def __init__(self, output_dir: Path, append: bool = False) -> None:
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.training_path = output_dir / "training_metrics.csv"
        self.evaluation_path = output_dir / "evaluation_metrics.csv"
        self.evaluation_games_path = output_dir / "evaluation_games.csv"
        self._ensure_csv(self.training_path, TRAINING_FIELDS, append)
        self._ensure_csv(self.evaluation_path, EVALUATION_FIELDS, append)
        self._ensure_csv(self.evaluation_games_path, EVALUATION_GAME_FIELDS, append)

    def write_config(self, payload: dict[str, Any]) -> None:
        self._write_json(self.output_dir / "run_config.json", payload)

    def log_training(self, payload: dict[str, Any]) -> None:
        self._append_csv(self.training_path, TRAINING_FIELDS, payload)

    def log_evaluation(self, payload: dict[str, Any]) -> None:
        self._append_csv(self.evaluation_path, EVALUATION_FIELDS, payload)

    def log_evaluation_games(self, rows: Iterable[dict[str, Any]]) -> None:
        with self.evaluation_games_path.open("a", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=EVALUATION_GAME_FIELDS)
            for payload in rows:
                writer.writerow({field: payload.get(field, "") for field in EVALUATION_GAME_FIELDS})

    def write_summary(self, payload: dict[str, Any]) -> None:
        self._write_json(self.output_dir / "run_summary.json", payload)

    @staticmethod
    def _ensure_csv(path: Path, fields: tuple[str, ...], append: bool) -> None:
        if append and path.exists() and path.stat().st_size > 0:
            return
        with path.open("w", newline="", encoding="utf-8") as output:
            csv.DictWriter(output, fieldnames=fields).writeheader()

    @staticmethod
    def _append_csv(path: Path, fields: tuple[str, ...], payload: dict[str, Any]) -> None:
        row = {field: payload.get(field, "") for field in fields}
        with path.open("a", newline="", encoding="utf-8") as output:
            csv.DictWriter(output, fieldnames=fields).writerow(row)

    @staticmethod
    def _write_json(path: Path, payload: dict[str, Any]) -> None:
        with path.open("w", encoding="utf-8") as output:
            json.dump(payload, output, indent=2, sort_keys=True)
            output.write("\n")


def wilson_interval(wins: int, games: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if games <= 0:
        return 0.0, 0.0
    probability = wins / games
    denominator = 1.0 + z * z / games
    center = (probability + z * z / (2.0 * games)) / denominator
    margin = (
        z
        * math.sqrt(probability * (1.0 - probability) / games + z * z / (4.0 * games * games))
        / denominator
    )
    return max(0.0, center - margin), min(1.0, center + margin)
