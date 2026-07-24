from __future__ import annotations

import csv
import math
import zlib
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Any, Iterable

from .agents import ROOT
from .statistics import (
    bootstrap_mean_interval,
    bradley_terry_ratings,
    holm_adjust,
    mcnemar_exact,
    median,
    paired_win_difference,
    quantile,
    wilson_interval,
)
from .storage import DEFAULT_OUTPUT_ROOT, PRESENTATION_ROOT, read_jsonl, suite_directory
from .suites import SUITE_NAMES, build_suite


DERIVED_ROOT = PRESENTATION_ROOT / "data" / "derived"
FIGURE_ROOT = PRESENTATION_ROOT / "figures" / "generated"
PPO_RUN = ROOT / "runs" / "ppo_ranking_v2_seed1"

TEAM_METRICS = (
    "captures",
    "friendly_returns",
    "discards",
    "skips",
    "cards_played",
    "safe_entries",
    "base_entries",
    "mean_decision_ms",
    "max_decision_ms",
    "average_safe_pawns",
    "average_track_pawns",
    "average_ready_pawns",
    "final_safe_pawns",
    "final_track_pawns",
    "final_ready_pawns",
)

MIXED_COMPOSITIONS = ("hh", "mm", "pp", "hm", "hp", "mp")
MIXED_HETEROGENEOUS_COMPOSITIONS = ("hm", "hp", "mp")


def aggregate_suite(suite_name: str, output_root: Path = DEFAULT_OUTPUT_ROOT) -> list[dict[str, Any]]:
    suite = build_suite(suite_name)
    rows = read_jsonl(suite_directory(output_root, suite_name) / "games.jsonl")
    by_cell: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_cell[str(row["cell_id"])].append(row)
    summaries = []
    for cell in suite.cells:
        games = sorted(by_cell.get(cell.cell_id, []), key=lambda row: int(row["game_index"]))
        summaries.append(_summarize_cell(cell, games))
    directory = suite_directory(output_root, suite_name)
    directory.mkdir(parents=True, exist_ok=True)
    write_csv(directory / "summary.csv", summaries)
    if suite_name == "main-agents":
        ratings = _main_ratings(rows)
        write_csv(directory / "bradley_terry.csv", ratings)
    elif suite_name == "ppo-ablation":
        write_csv(directory / "paired_ablation.csv", _ppo_ablation_test(rows))
    elif suite_name == "mixed-teams":
        write_csv(directory / "pairwise_tests.csv", _mixed_pairwise_tests(rows))
        write_csv(directory / "composition_summary.csv", _mixed_composition_summary(rows))
        write_csv(directory / "order_effects.csv", _mixed_order_effects(rows))
        additivity, ratings = _mixed_additivity_analysis(rows)
        write_csv(directory / "additivity_test.csv", additivity)
        write_csv(directory / "composition_ratings.csv", ratings)
        write_csv(directory / "homogeneous_replication.csv", _mixed_homogeneous_replication(rows, output_root))
    elif suite_name == "mc-rollout-policy":
        write_csv(directory / "paired_tests.csv", _mc_policy_tests(rows))
    elif suite_name == "mc-budget":
        write_csv(directory / "paired_tests.csv", _mc_budget_tests(rows))
    return summaries


def aggregate_all(output_root: Path = DEFAULT_OUTPUT_ROOT) -> list[dict[str, Any]]:
    clean_ppo_artifacts()
    import_ppo_final_evaluation()
    all_rows = []
    for suite_name in SUITE_NAMES:
        summaries = aggregate_suite(suite_name, output_root)
        all_rows.extend({"suite": suite_name, **row} for row in summaries)
    output_root.mkdir(parents=True, exist_ok=True)
    write_csv(output_root / "all_summaries.csv", all_rows)
    generate_figures(output_root)
    return all_rows


def clean_ppo_artifacts() -> dict[str, Path]:
    DERIVED_ROOT.mkdir(parents=True, exist_ok=True)
    training_source = PPO_RUN / "training_metrics.csv"
    evaluation_source = PPO_RUN / "evaluation_metrics.csv"
    games_source = PPO_RUN / "evaluation_games.csv"
    outputs = {
        "training": DERIVED_ROOT / "ppo_training_metrics_clean.csv",
        "evaluations": DERIVED_ROOT / "ppo_evaluation_metrics_clean.csv",
        "games": DERIVED_ROOT / "ppo_evaluation_games_clean.csv",
    }

    training = _read_csv(training_source)
    deduplicated = {}
    for row in training:
        deduplicated[(int(row["update"]), int(row["games_completed"]))] = row
    write_csv(outputs["training"], [deduplicated[key] for key in sorted(deduplicated)])

    evaluations = _read_csv(evaluation_source)
    evaluation_keys = {}
    for row in evaluations:
        key = (
            int(row["evaluation"]),
            row["phase"],
            row["policy"],
            row["opponent"],
            int(row["games_completed"]),
        )
        evaluation_keys[key] = row
    write_csv(outputs["evaluations"], [evaluation_keys[key] for key in sorted(evaluation_keys)])

    evaluation_games = _read_csv(games_source)
    game_keys = {}
    for row in evaluation_games:
        key = (
            int(row["evaluation"]),
            row["phase"],
            row["policy"],
            row["opponent"],
            int(row["game_index"]),
        )
        game_keys[key] = row
    cleaned_games = [game_keys[key] for key in sorted(game_keys)]
    _validate_evaluation_groups(cleaned_games)
    write_csv(outputs["games"], cleaned_games)
    return outputs


def import_ppo_final_evaluation() -> list[dict[str, Any]]:
    clean_path = clean_ppo_artifacts()["games"]
    rows = _read_csv(clean_path)
    selected = [
        row
        for row in rows
        if row["phase"] == "final_evaluation" and row["policy"] == "final_actor"
    ]
    summaries = []
    for opponent in ("advanced", "ranking"):
        games = [row for row in selected if row["opponent"] == opponent]
        completed = [row for row in games if not _bool(row["capped"])]
        wins = sum(_bool(row["won"]) for row in completed)
        low, high = wilson_interval(wins, len(completed))
        summaries.append(
            {
                "policy": "PPO",
                "opponent": opponent,
                "games": len(games),
                "completed_games": len(completed),
                "wins": wins,
                "win_rate": wins / len(completed) if completed else 0.0,
                "ci95_low": low,
                "ci95_high": high,
                "average_game_length": _mean(float(row["game_length"]) for row in games),
                "average_captures": _mean(float(row["rl_captures"]) for row in games),
                "average_discards": _mean(float(row["rl_discards"]) for row in games),
                "average_safe_pawns": _mean(float(row["average_rl_safe_pawns"]) for row in games),
            }
        )
    DERIVED_ROOT.mkdir(parents=True, exist_ok=True)
    write_csv(DERIVED_ROOT / "ppo_final_evaluation_summary.csv", summaries)
    return summaries


def generate_figures(
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    suite_names: Iterable[str] | None = None,
) -> None:
    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn as sns

    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    selected = set(SUITE_NAMES if suite_names is None else suite_names)

    main_summary = _summary_frame(output_root, "main-agents") if "main-agents" in selected else pd.DataFrame()
    if _summary_is_complete(main_summary):
        pairwise = main_summary[main_summary["cell_id"] != "random_mirror"].copy()
        if not pairwise.empty:
            pairwise = pairwise.sort_values("win_rate")
            fig, ax = plt.subplots(figsize=(9.2, 5.4))
            errors = [
                ((pairwise["win_rate"] - pairwise["ci95_low"]) * 100.0).clip(lower=0.0).to_numpy(),
                ((pairwise["ci95_high"] - pairwise["win_rate"]) * 100.0).clip(lower=0.0).to_numpy(),
            ]
            ax.errorbar(
                (pairwise["win_rate"] * 100.0).to_numpy(),
                pairwise["label"].to_list(),
                xerr=errors,
                fmt="o",
                color="#165b3a",
                capsize=3,
            )
            ax.axvline(50.0, color="#777777", linewidth=1, linestyle="--")
            ax.set_xlim(-1.0, 57.0)
            ax.set_xlabel("Stopa pobjeda prvog navedenog tima (%)")
            ax.set_ylabel("")
            ax.set_title("Parne usporedbe homogenih timova")
            _save_figure(fig, "main_pairwise_win_rates")
    rating_path = suite_directory(output_root, "main-agents") / "bradley_terry.csv"
    if rating_path.exists() and rating_path.stat().st_size:
        ratings = pd.read_csv(rating_path).sort_values("rating")
        ratings = ratings[~ratings["agent"].str.startswith("Nasumični")].copy()
        center = ratings["rating"].mean()
        for column in ("rating", "ci95_low", "ci95_high"):
            ratings[column] = ratings[column] - center
        fig, ax = plt.subplots(figsize=(8.5, 4.8))
        errors = [
            (ratings["rating"] - ratings["ci95_low"]).to_numpy(),
            (ratings["ci95_high"] - ratings["rating"]).to_numpy(),
        ]
        ax.errorbar(
            ratings["rating"].to_numpy(),
            ratings["agent"].to_list(),
            xerr=errors,
            fmt="o",
            color="#165b3a",
            capsize=3,
        )
        ax.axvline(0, color="#777777", linewidth=1)
        ax.set_xlabel("Bradley-Terry ocjena centrirana na prosjek (Elo skala)")
        ax.set_ylabel("")
        ax.set_title("Relativna snaga strukturiranih homogenih timova")
        _save_figure(fig, "main_agent_ratings")

    mixed = _summary_frame(output_root, "mixed-teams") if "mixed-teams" in selected else pd.DataFrame()
    if _summary_is_complete(mixed):
        _mixed_team_figures(output_root, mixed)

    policy = (
        _summary_frame(output_root, "mc-rollout-policy")
        if "mc-rollout-policy" in selected
        else pd.DataFrame()
    )
    if _summary_is_complete(policy):
        policy_labels = {
            "random": "Nasumična",
            "advanced_heuristic": "Napredna heuristička",
            "ppo": "PPO",
        }
        opponent_labels = {
            "random": "Nasumični",
            "heuristic": "Heuristički",
            "ppo": "PPO",
        }
        display_policy = policy.assign(
            rollout_policy=policy["rollout_policy"].map(policy_labels),
            actual_opponent=policy["actual_opponent"].map(opponent_labels),
        )
        pivot = display_policy.pivot(
            index="rollout_policy",
            columns="actual_opponent",
            values="win_rate",
        )
        pivot = pivot.reindex(
            index=["Nasumična", "Napredna heuristička", "PPO"],
            columns=["Nasumični", "Heuristički", "PPO"],
        ) * 100.0
        _heatmap(pivot, "Pretpostavka rollout politike", "Stvarni protivnik", "Monte Carlo: politika simulacije", "mc_rollout_policy_heatmap")

    budget = _summary_frame(output_root, "mc-budget") if "mc-budget" in selected else pd.DataFrame()
    if _summary_is_complete(budget):
        pivot = budget.pivot(index="top_k", columns="rollouts_per_action", values="win_rate") * 100.0
        _heatmap(pivot, "top_k", "Broj simulacija po akciji", "Osjetljivost Monte Carlo pretraživanja", "mc_budget_heatmap")

    latency = _summary_frame(output_root, "mc-latency") if "mc-latency" in selected else pd.DataFrame()
    if _summary_is_complete(budget) and _summary_is_complete(latency):
        joined = budget.merge(latency, on=["top_k", "rollouts_per_action"], suffixes=("_quality", "_latency"))
        fig, ax = plt.subplots(figsize=(7.5, 5.2))
        ax.scatter(
            joined["team_x_mc_mean_decision_ms_latency"].to_numpy(),
            (joined["win_rate_quality"] * 100.0).to_numpy(),
            color="#245f9e",
        )
        for _, row in joined.iterrows():
            ax.annotate(
                f"{int(row['top_k'])}/{int(row['rollouts_per_action'])}",
                (row["team_x_mc_mean_decision_ms_latency"], row["win_rate_quality"] * 100.0),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=8,
            )
        ax.set_xlabel("Prosječno vrijeme odluke (ms)")
        ax.set_ylabel("Stopa pobjeda (%)")
        ax.set_title("Odnos brzine i kvalitete Monte Carlo odluka")
        _save_figure(fig, "mc_speed_quality")

    if "ppo-ablation" in selected:
        _ppo_learning_curve()
        _ppo_ablation_figure(output_root)


def _summary_is_complete(frame) -> bool:
    if frame.empty or "games" not in frame or "planned_games" not in frame:
        return False
    return bool((frame["games"] >= frame["planned_games"]).all())


def _summarize_cell(cell, games: list[dict[str, Any]]) -> dict[str, Any]:
    completed = [game for game in games if not bool(game["capped"]) and game["x_won"] is not None]
    wins = sum(bool(game["x_won"]) for game in completed)
    low, high = wilson_interval(wins, len(completed))
    turns = [float(game["turns"]) for game in games]
    summary = {
        "cell_id": cell.cell_id,
        "label": cell.label,
        "team_x_label": cell.team_x.label,
        "team_y_label": cell.team_y.label,
        "planned_games": cell.games,
        "games": len(games),
        "completed_games": len(completed),
        "capped_games": len(games) - len(completed),
        "completion_rate": len(completed) / len(games) if games else 0.0,
        "wins": wins,
        "losses": len(completed) - wins,
        "win_rate": wins / len(completed) if completed else 0.0,
        "ci95_low": low,
        "ci95_high": high,
        "average_game_length": _mean(turns),
        "stddev_game_length": pstdev(turns) if len(turns) > 1 else 0.0,
        "median_game_length": median(turns),
        "q1_game_length": quantile(turns, 0.25),
        "q3_game_length": quantile(turns, 0.75),
        **dict(cell.tags),
    }
    bootstrap_seed = zlib.crc32(cell.cell_id.encode("utf-8"))
    _add_bootstrap_interval(summary, "game_length", turns, bootstrap_seed)
    for side_name in ("team_x", "team_y"):
        for metric in TEAM_METRICS:
            summary[f"{side_name}_{metric}"] = _mean(
                float(game[side_name].get(metric, 0.0)) for game in games
            )
    for offset, metric in enumerate(("captures", "discards", "average_safe_pawns"), start=1):
        values = [float(game["team_x"].get(metric, 0.0)) for game in games]
        _add_bootstrap_interval(summary, f"team_x_{metric}", values, bootstrap_seed + offset)

    total_decisions = sum(
        int(game["team_x"].get("play_decisions", 0))
        + int(game["team_x"].get("swap_decisions", 0))
        for game in games
    )
    total_seconds = sum(float(game["team_x"].get("decision_seconds", 0.0)) for game in games)
    summary["team_x_pooled_decision_ms"] = 1_000.0 * total_seconds / max(1, total_decisions)

    latency_values = [
        float(value)
        for game in games
        for value in game["team_x"].get("decision_latencies_ms", [])
    ]
    summary["team_x_latency_p50_ms"] = median(latency_values)
    summary["team_x_latency_p95_ms"] = quantile(latency_values, 0.95)
    mc_agents = [
        agent
        for game in games
        for agent in game.get("agents", {}).values()
        if agent.get("team_role") == "x" and agent.get("kind") == "monte_carlo"
    ]
    mc_decisions = sum(int(agent.get("play_decisions", 0)) for agent in mc_agents)
    mc_seconds = sum(float(agent.get("play_seconds", 0.0)) for agent in mc_agents)
    mc_latencies = [
        float(value)
        for agent in mc_agents
        for value in agent.get("play_latencies_ms", [])
    ]
    summary["team_x_mc_play_decisions"] = mc_decisions
    summary["team_x_mc_mean_decision_ms"] = 1_000.0 * mc_seconds / max(1, mc_decisions)
    summary["team_x_mc_latency_p50_ms"] = median(mc_latencies)
    summary["team_x_mc_latency_p95_ms"] = quantile(mc_latencies, 0.95)
    return summary


def _main_ratings(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    matches = [
        (str(row["team_x_label"]), str(row["team_y_label"]), bool(row["x_won"]))
        for row in rows
        if not row["capped"] and row["x_won"] is not None and row["team_x_label"] != row["team_y_label"]
    ]
    return bradley_terry_ratings(matches)


def _ppo_ablation_test(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not rows:
        return []
    clean_games = _read_csv(clean_ppo_artifacts()["games"])
    ppo_rows = [
        row
        for row in clean_games
        if row["phase"] == "final_evaluation"
        and row["policy"] == "final_actor"
        and row["opponent"] == "advanced"
        and not _bool(row["capped"])
    ]
    ppo = {int(row["seed"]): _bool(row["won"]) for row in ppo_rows}
    supervised = {
        int(row["seed"]): bool(row["x_won"])
        for row in rows
        if not row["capped"] and row["x_won"] is not None
    }
    paired = paired_win_difference(ppo, supervised, seed=2026)
    exact = mcnemar_exact(ppo, supervised)
    common = set(ppo).intersection(supervised)
    ppo_wins = sum(ppo[seed] for seed in common)
    supervised_wins = sum(supervised[seed] for seed in common)
    return [
        {
            "comparison": "PPO - nadzirani model, protiv naprednog heurističkog agenta",
            "paired_games": len(common),
            "ppo_wins": ppo_wins,
            "ppo_win_rate": ppo_wins / len(common) if common else 0.0,
            "supervised_wins": supervised_wins,
            "supervised_win_rate": supervised_wins / len(common) if common else 0.0,
            "paired_difference": paired["difference"],
            "difference_ci95_low": paired["ci95_low"],
            "difference_ci95_high": paired["ci95_high"],
            "ppo_only_wins": exact["left_only_wins"],
            "supervised_only_wins": exact["right_only_wins"],
            "mcnemar_p_value": exact["p_value"],
        }
    ]


def _mixed_team_records(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    records: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if bool(row["capped"]) or row["x_won"] is None:
            continue
        composition_x = str(row["tags"]["composition_x"])
        composition_y = str(row["tags"]["composition_y"])
        records[composition_x].append(
            {
                "won": bool(row["x_won"]),
                "metrics": row["team_x"],
                "turns": int(row["turns"]),
                "side": str(row["team_x_side"]),
                "reversed": bool(row["team_x_order_reversed"]),
                "opponent": composition_y,
                "game_index": int(row["game_index"]),
            }
        )
        records[composition_y].append(
            {
                "won": not bool(row["x_won"]),
                "metrics": row["team_y"],
                "turns": int(row["turns"]),
                "side": str(row["team_y_side"]),
                "reversed": bool(row["team_y_order_reversed"]),
                "opponent": composition_x,
                "game_index": int(row["game_index"]),
            }
        )
    return records


def _mixed_pairwise_tests(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from scipy.stats import binomtest

    tests = []
    for cell in build_suite("mixed-teams").cells:
        games = [
            row
            for row in rows
            if row["cell_id"] == cell.cell_id and not bool(row["capped"]) and row["x_won"] is not None
        ]
        wins = sum(bool(row["x_won"]) for row in games)
        losses = len(games) - wins
        low, high = wilson_interval(wins, len(games))
        p_value = float(binomtest(wins, len(games), 0.5).pvalue) if games else 1.0
        tests.append(
            {
                "cell_id": cell.cell_id,
                "composition_x": cell.tags["composition_x"],
                "composition_y": cell.tags["composition_y"],
                "games": len(games),
                "wins": wins,
                "losses": losses,
                "win_rate": wins / len(games) if games else 0.0,
                "ci95_low": low,
                "ci95_high": high,
                "binomial_p_value": p_value,
            }
        )
    adjusted = holm_adjust([float(row["binomial_p_value"]) for row in tests])
    for row, value in zip(tests, adjusted):
        row["holm_adjusted_p_value"] = value
    return tests


def _mixed_composition_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    records = _mixed_team_records(rows)
    summaries = []
    for composition in MIXED_COMPOSITIONS:
        games = records.get(composition, [])
        wins = sum(bool(game["won"]) for game in games)
        low, high = wilson_interval(wins, len(games))

        def metric_mean(name: str) -> float:
            return _mean(float(game["metrics"].get(name, 0.0)) for game in games)

        summaries.append(
            {
                "composition": composition,
                "label": composition.upper(),
                "games": len(games),
                "wins": wins,
                "losses": len(games) - wins,
                "win_rate": wins / len(games) if games else 0.0,
                "ci95_low": low,
                "ci95_high": high,
                "average_game_length": _mean(float(game["turns"]) for game in games),
                "average_captures": metric_mean("captures"),
                "average_friendly_returns": metric_mean("friendly_returns"),
                "average_discards": metric_mean("discards"),
                "average_safe_entries": metric_mean("safe_entries"),
                "average_base_entries": metric_mean("base_entries"),
                "average_safe_pawns": metric_mean("average_safe_pawns"),
                "average_track_pawns": metric_mean("average_track_pawns"),
                "average_ready_pawns": metric_mean("average_ready_pawns"),
                "average_final_safe_pawns": metric_mean("final_safe_pawns"),
            }
        )
    return summaries


def _mixed_order_effects(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    records = _mixed_team_records(rows)
    effects = []
    for composition in MIXED_HETEROGENEOUS_COMPOSITIONS:
        games = records.get(composition, [])
        canonical = [game for game in games if not bool(game["reversed"])]
        reversed_order = [game for game in games if bool(game["reversed"])]
        canonical_wins = sum(bool(game["won"]) for game in canonical)
        reversed_wins = sum(bool(game["won"]) for game in reversed_order)
        canonical_low, canonical_high = wilson_interval(canonical_wins, len(canonical))
        reversed_low, reversed_high = wilson_interval(reversed_wins, len(reversed_order))
        model = _fit_mixed_order_model(games)
        effects.append(
            {
                "composition": composition,
                "canonical_order": f"{composition[0].upper()}-{composition[1].upper()}",
                "reversed_order": f"{composition[1].upper()}-{composition[0].upper()}",
                "canonical_games": len(canonical),
                "canonical_wins": canonical_wins,
                "canonical_win_rate": canonical_wins / len(canonical) if canonical else 0.0,
                "canonical_ci95_low": canonical_low,
                "canonical_ci95_high": canonical_high,
                "reversed_games": len(reversed_order),
                "reversed_wins": reversed_wins,
                "reversed_win_rate": reversed_wins / len(reversed_order) if reversed_order else 0.0,
                "reversed_ci95_low": reversed_low,
                "reversed_ci95_high": reversed_high,
                "raw_difference": (
                    reversed_wins / len(reversed_order) - canonical_wins / len(canonical)
                    if canonical and reversed_order
                    else 0.0
                ),
                **model,
            }
        )
    adjusted = holm_adjust([float(row["adjusted_p_value"]) for row in effects])
    for row, value in zip(effects, adjusted):
        row["holm_adjusted_p_value"] = value
    return effects


def _fit_mixed_order_model(games: list[dict[str, Any]]) -> dict[str, Any]:
    import numpy as np
    from scipy.optimize import minimize

    if not games:
        return {
            "adjusted_log_odds": 0.0,
            "adjusted_odds_ratio": 1.0,
            "adjusted_odds_ratio_ci95_low": 1.0,
            "adjusted_odds_ratio_ci95_high": 1.0,
            "adjusted_p_value": 1.0,
        }

    opponents = sorted({str(game["opponent"]) for game in games})
    design = []
    outcomes = []
    groups = []
    for game in games:
        design.append(
            [
                1.0,
                float(bool(game["reversed"])),
                float(game["side"] == "A"),
                *(float(game["opponent"] == opponent) for opponent in opponents[1:]),
            ]
        )
        outcomes.append(float(bool(game["won"])))
        groups.append(int(game["game_index"]))
    x = np.asarray(design, dtype=np.float64)
    y = np.asarray(outcomes, dtype=np.float64)
    group_ids = np.asarray(groups, dtype=np.int64)

    def objective(parameters):
        logits = x @ parameters
        return float(np.sum(np.logaddexp(0.0, logits) - y * logits))

    fit = minimize(objective, np.zeros(x.shape[1]), method="BFGS")
    probabilities = 1.0 / (1.0 + np.exp(-(x @ fit.x)))
    information = x.T @ ((probabilities * (1.0 - probabilities))[:, None] * x)
    bread = np.linalg.pinv(information)
    meat = np.zeros_like(bread)
    unique_groups = np.unique(group_ids)
    for group_id in unique_groups:
        mask = group_ids == group_id
        score = x[mask].T @ (y[mask] - probabilities[mask])
        meat += np.outer(score, score)
    group_count = len(unique_groups)
    observation_count, parameter_count = x.shape
    correction = (
        group_count / max(1, group_count - 1)
        * (observation_count - 1) / max(1, observation_count - parameter_count)
    )
    covariance = correction * bread @ meat @ bread
    coefficient = float(fit.x[1])
    standard_error = math.sqrt(max(0.0, float(covariance[1, 1])))
    z_score = coefficient / standard_error if standard_error else 0.0
    p_value = math.erfc(abs(z_score) / math.sqrt(2.0))
    low = coefficient - 1.959963984540054 * standard_error
    high = coefficient + 1.959963984540054 * standard_error
    return {
        "adjusted_log_odds": coefficient,
        "adjusted_odds_ratio": math.exp(coefficient),
        "adjusted_odds_ratio_ci95_low": math.exp(low),
        "adjusted_odds_ratio_ci95_high": math.exp(high),
        "adjusted_p_value": p_value,
    }


def _mixed_additivity_analysis(
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    import numpy as np
    from scipy.optimize import minimize
    from scipy.stats import chi2

    pair_counts: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    for row in rows:
        if bool(row["capped"]) or row["x_won"] is None:
            continue
        key = (str(row["tags"]["composition_x"]), str(row["tags"]["composition_y"]))
        pair_counts[key][0 if bool(row["x_won"]) else 1] += 1
    if not pair_counts:
        return [], []

    reference = MIXED_COMPOSITIONS[-1]
    free = MIXED_COMPOSITIONS[:-1]
    free_index = {name: index for index, name in enumerate(free)}

    def full_objective(parameters):
        utilities = {
            name: float(parameters[free_index[name]]) if name in free_index else 0.0
            for name in MIXED_COMPOSITIONS
        }
        loss = 0.0
        for (left, right), (left_wins, right_wins) in pair_counts.items():
            delta = float(np.clip(utilities[left] - utilities[right], -30.0, 30.0))
            loss += left_wins * float(np.logaddexp(0.0, -delta))
            loss += right_wins * float(np.logaddexp(0.0, delta))
        return loss

    full_fit = minimize(full_objective, np.zeros(len(free)), method="L-BFGS-B")
    full_utilities = {
        name: float(full_fit.x[free_index[name]]) if name in free_index else 0.0
        for name in MIXED_COMPOSITIONS
    }
    full_center = _mean(full_utilities.values())
    full_utilities = {name: value - full_center for name, value in full_utilities.items()}

    constituent_counts = {
        "hh": (0, 0),
        "mm": (2, 0),
        "pp": (0, 2),
        "hm": (1, 0),
        "hp": (0, 1),
        "mp": (1, 1),
    }

    def additive_objective(parameters):
        monte_carlo_strength, ppo_strength = parameters
        utilities = {
            name: counts[0] * monte_carlo_strength + counts[1] * ppo_strength
            for name, counts in constituent_counts.items()
        }
        loss = 0.0
        for (left, right), (left_wins, right_wins) in pair_counts.items():
            delta = float(np.clip(utilities[left] - utilities[right], -30.0, 30.0))
            loss += left_wins * float(np.logaddexp(0.0, -delta))
            loss += right_wins * float(np.logaddexp(0.0, delta))
        return loss

    additive_fit = minimize(additive_objective, np.zeros(2), method="L-BFGS-B")
    monte_carlo_strength, ppo_strength = (float(value) for value in additive_fit.x)
    additive_utilities = {
        name: counts[0] * monte_carlo_strength + counts[1] * ppo_strength
        for name, counts in constituent_counts.items()
    }
    additive_center = _mean(additive_utilities.values())
    additive_utilities = {
        name: value - additive_center
        for name, value in additive_utilities.items()
    }
    likelihood_ratio = 2.0 * (float(additive_fit.fun) - float(full_fit.fun))
    degrees_of_freedom = 3
    p_value = float(chi2.sf(likelihood_ratio, degrees_of_freedom))
    elo_scale = 400.0 / math.log(10.0)
    test = [
        {
            "full_model_negative_log_likelihood": float(full_fit.fun),
            "additive_model_negative_log_likelihood": float(additive_fit.fun),
            "likelihood_ratio": likelihood_ratio,
            "degrees_of_freedom": degrees_of_freedom,
            "p_value": p_value,
            "monte_carlo_vs_heuristic_per_agent_elo": monte_carlo_strength * elo_scale,
            "ppo_vs_heuristic_per_agent_elo": ppo_strength * elo_scale,
        }
    ]
    ratings = [
        {
            "composition": composition,
            "full_model_elo": full_utilities[composition] * elo_scale,
            "additive_model_elo": additive_utilities[composition] * elo_scale,
            "interaction_residual_elo": (
                full_utilities[composition] - additive_utilities[composition]
            )
            * elo_scale,
        }
        for composition in MIXED_COMPOSITIONS
    ]
    return test, ratings


def _mixed_homogeneous_replication(
    rows: list[dict[str, Any]],
    output_root: Path,
) -> list[dict[str, Any]]:
    main_path = suite_directory(output_root, "main-agents") / "summary.csv"
    if not main_path.is_file() or main_path.stat().st_size == 0:
        return []
    main = {row["cell_id"]: row for row in _read_csv(main_path)}
    comparisons = (
        ("hh_vs_mm", "heuristic_vs_monte_carlo"),
        ("hh_vs_pp", "heuristic_vs_ppo"),
        ("mm_vs_pp", "monte_carlo_vs_ppo"),
    )
    replication = []
    for mixed_cell, main_cell in comparisons:
        if main_cell not in main:
            continue
        mixed_games = [
            row
            for row in rows
            if row["cell_id"] == mixed_cell and not bool(row["capped"]) and row["x_won"] is not None
        ]
        mixed_wins = sum(bool(row["x_won"]) for row in mixed_games)
        main_games = int(main[main_cell]["completed_games"])
        main_wins = int(main[main_cell]["wins"])
        main_rate = main_wins / main_games
        mixed_rate = mixed_wins / len(mixed_games) if mixed_games else 0.0
        pooled = (main_wins + mixed_wins) / max(1, main_games + len(mixed_games))
        standard_error = math.sqrt(
            pooled
            * (1.0 - pooled)
            * (1.0 / max(1, main_games) + 1.0 / max(1, len(mixed_games)))
        )
        z_score = (mixed_rate - main_rate) / standard_error if standard_error else 0.0
        replication.append(
            {
                "mixed_cell": mixed_cell,
                "main_cell": main_cell,
                "main_games": main_games,
                "main_win_rate": main_rate,
                "replication_games": len(mixed_games),
                "replication_win_rate": mixed_rate,
                "difference": mixed_rate - main_rate,
                "two_proportion_p_value": math.erfc(abs(z_score) / math.sqrt(2.0)),
            }
        )
    return replication


def _mc_policy_tests(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not rows:
        return []
    tests = []
    for opponent in ("random", "heuristic", "ppo"):
        reference_id = f"advanced_vs_{opponent}"
        for policy in ("random", "ppo"):
            candidate_id = f"{policy}_vs_{opponent}"
            result = _paired_result(rows, candidate_id, reference_id)
            result.update(
                {
                    "actual_opponent": opponent,
                    "candidate_policy": policy,
                    "reference_policy": "advanced_heuristic",
                }
            )
            tests.append(result)
    _add_holm_values(tests)
    return tests


def _mc_budget_tests(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not rows:
        return []
    reference_id = "top3_rollouts2"
    candidate_ids = sorted({str(row["cell_id"]) for row in rows if row["cell_id"] != reference_id})
    tests = []
    for candidate_id in candidate_ids:
        result = _paired_result(rows, candidate_id, reference_id)
        result.update({"candidate_budget": candidate_id, "reference_budget": reference_id})
        tests.append(result)
    _add_holm_values(tests)
    return tests


def _paired_result(
    rows: list[dict[str, Any]],
    candidate_id: str,
    reference_id: str,
) -> dict[str, Any]:
    candidate = {
        int(row["seed"]): bool(row["x_won"])
        for row in rows
        if row["cell_id"] == candidate_id and not row["capped"] and row["x_won"] is not None
    }
    reference = {
        int(row["seed"]): bool(row["x_won"])
        for row in rows
        if row["cell_id"] == reference_id and not row["capped"] and row["x_won"] is not None
    }
    paired = paired_win_difference(candidate, reference, seed=2026)
    exact = mcnemar_exact(candidate, reference)
    return {
        "candidate_cell": candidate_id,
        "reference_cell": reference_id,
        "paired_games": paired["pairs"],
        "paired_win_rate_difference": paired["difference"],
        "difference_ci95_low": paired["ci95_low"],
        "difference_ci95_high": paired["ci95_high"],
        "candidate_only_wins": exact["left_only_wins"],
        "reference_only_wins": exact["right_only_wins"],
        "mcnemar_p_value": exact["p_value"],
    }


def _add_holm_values(rows: list[dict[str, Any]]) -> None:
    adjusted = holm_adjust([float(row["mcnemar_p_value"]) for row in rows])
    for row, value in zip(rows, adjusted):
        row["holm_adjusted_p_value"] = value


def _add_bootstrap_interval(
    summary: dict[str, Any],
    name: str,
    values: list[float],
    seed: int,
) -> None:
    low, high = bootstrap_mean_interval(values, seed=seed)
    summary[f"{name}_bootstrap_ci95_low"] = low
    summary[f"{name}_bootstrap_ci95_high"] = high


def _validate_evaluation_groups(rows: list[dict[str, str]]) -> None:
    groups: dict[tuple[str, ...], int] = defaultdict(int)
    for row in rows:
        key = (row["evaluation"], row["phase"], row["policy"], row["opponent"])
        groups[key] += 1
    invalid = []
    for key, count in groups.items():
        phase = key[1]
        expected = 2_000 if phase == "final_evaluation" else 500
        if count != expected:
            invalid.append((key, count, expected))
    if invalid:
        details = ", ".join(f"{key}: {count} (expected {expected})" for key, count, expected in invalid)
        raise ValueError(f"Unexpected PPO evaluation group sizes: {details}")


def _summary_frame(output_root: Path, suite_name: str):
    import pandas as pd

    path = suite_directory(output_root, suite_name) / "summary.csv"
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    frame = pd.read_csv(path)
    if "games" in frame.columns:
        frame = frame[frame["games"] > 0]
    return frame


def _pairwise_heatmap(frame, x_column: str, y_column: str, title: str, filename: str) -> None:
    import pandas as pd

    names = sorted(set(frame[x_column]).union(frame[y_column]))
    matrix = pd.DataFrame(50.0, index=names, columns=names)
    for _, row in frame.iterrows():
        left, right = row[x_column], row[y_column]
        value = float(row["win_rate"]) * 100.0
        matrix.loc[left, right] = value
        matrix.loc[right, left] = 100.0 - value
    _heatmap(matrix, "Tim u retku", "Tim u stupcu", title, filename)


def _mixed_team_figures(output_root: Path, mixed) -> None:
    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn as sns
    from matplotlib.lines import Line2D

    directory = suite_directory(output_root, "mixed-teams")
    pairwise_path = directory / "pairwise_tests.csv"
    composition_path = directory / "composition_summary.csv"
    order_path = directory / "order_effects.csv"
    if not all(path.is_file() and path.stat().st_size for path in (pairwise_path, composition_path, order_path)):
        return

    pairwise = pd.read_csv(pairwise_path)
    composition = pd.read_csv(composition_path)
    effects = pd.read_csv(order_path)
    labels = [name.upper() for name in MIXED_COMPOSITIONS]
    matrix = pd.DataFrame(50.0, index=labels, columns=labels)
    annotations = pd.DataFrame("50,0", index=labels, columns=labels)
    significant_pairs = {
        (str(row["composition_x"]).upper(), str(row["composition_y"]).upper())
        for _, row in pairwise.iterrows()
        if float(row["holm_adjusted_p_value"]) < 0.05
    }
    for _, row in mixed.iterrows():
        left = str(row["composition_x"]).upper()
        right = str(row["composition_y"]).upper()
        value = float(row["win_rate"]) * 100.0
        significant = (left, right) in significant_pairs
        suffix = "*" if significant else ""
        matrix.loc[left, right] = value
        matrix.loc[right, left] = 100.0 - value
        annotations.loc[left, right] = f"{value:.1f}{suffix}".replace(".", ",")
        annotations.loc[right, left] = f"{100.0 - value:.1f}{suffix}".replace(".", ",")

    fig, (heatmap_ax, ranking_ax) = plt.subplots(
        1,
        2,
        figsize=(13.0, 5.5),
        gridspec_kw={"width_ratios": (1.15, 0.85)},
    )
    sns.heatmap(
        matrix,
        annot=annotations,
        fmt="",
        cmap="RdYlGn",
        vmin=35.0,
        vmax=65.0,
        center=50.0,
        square=True,
        linewidths=0.5,
        linecolor="#ffffff",
        cbar_kws={"label": "Stopa pobjeda tima u retku (%)"},
        ax=heatmap_ax,
    )
    heatmap_ax.set_xlabel("Protivnički sastav")
    heatmap_ax.set_ylabel("Promatrani sastav")
    heatmap_ax.set_title("Izravne usporedbe")
    heatmap_ax.text(
        0.0,
        -0.17,
        "* Holm-korigirani p < 0,05",
        transform=heatmap_ax.transAxes,
        fontsize=8,
    )

    ranking = composition.sort_values("win_rate")
    values = ranking["win_rate"] * 100.0
    errors = [
        ((ranking["win_rate"] - ranking["ci95_low"]) * 100.0).clip(lower=0.0).to_numpy(),
        ((ranking["ci95_high"] - ranking["win_rate"]) * 100.0).clip(lower=0.0).to_numpy(),
    ]
    ranking_ax.errorbar(
        values.to_numpy(),
        ranking["label"].to_list(),
        xerr=errors,
        fmt="o",
        color="#165b3a",
        capsize=3,
        markersize=5,
    )
    ranking_ax.axvline(50.0, color="#777777", linewidth=1, linestyle="--")
    ranking_ax.set_xlim(35.0, 65.0)
    ranking_ax.set_xlabel("Stopa pobjeda protiv svih pet sastava (%)")
    ranking_ax.set_ylabel("")
    ranking_ax.set_title("Uspješnost prema svim protivnicima")
    ranking_ax.grid(axis="y", visible=False)
    _save_figure(fig, "mixed_team_results")

    agent_colors = {"H": "#52796f", "M": "#c08a00", "P": "#245f9e"}
    positions = []
    values = []
    lower_errors = []
    upper_errors = []
    tick_labels = []
    first_agents = []
    for group_index, composition_name in enumerate(MIXED_HETEROGENEOUS_COMPOSITIONS):
        row = effects[effects["composition"] == composition_name].iloc[0]
        for offset, prefix in enumerate(("canonical", "reversed")):
            position = group_index * 3 + offset
            rate = float(row[f"{prefix}_win_rate"]) * 100.0
            low = float(row[f"{prefix}_ci95_low"]) * 100.0
            high = float(row[f"{prefix}_ci95_high"]) * 100.0
            order_label = str(row[f"{prefix}_order"])
            positions.append(position)
            values.append(rate)
            lower_errors.append(max(0.0, rate - low))
            upper_errors.append(max(0.0, high - rate))
            tick_labels.append(order_label.replace("-", " \u2192 "))
            first_agents.append(order_label[0])

    fig, ax = plt.subplots(figsize=(9.2, 5.1))
    for position, value, lower, upper, first_agent in zip(
        positions,
        values,
        lower_errors,
        upper_errors,
        first_agents,
    ):
        ax.errorbar(
            position,
            value,
            yerr=([lower], [upper]),
            fmt="o",
            color=agent_colors[first_agent],
            capsize=4,
            markersize=7,
        )
        ax.annotate(
            f"{value:.1f}%".replace(".", ","),
            (position, value),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )
    ax.axhline(50.0, color="#777777", linewidth=1, linestyle="--")
    ax.axvline(2.0, color="#d3d3d3", linewidth=1)
    ax.axvline(5.0, color="#d3d3d3", linewidth=1)
    ax.set_xticks(positions, tick_labels)
    ax.set_ylim(32.0, 66.0)
    ax.set_ylabel("Stopa pobjeda protiv svih pet sastava (%)")
    ax.set_xlabel("Redoslijed agenata unutar tima")
    ax.set_title("Utjecaj mjesta agenta unutar mješovitog tima")
    ax.legend(
        handles=[
            Line2D([0], [0], marker="o", color="none", markerfacecolor=color, markeredgecolor=color, label=f"{agent} prvi")
            for agent, color in agent_colors.items()
        ],
        title="Prvo mjesto",
        loc="lower right",
        frameon=True,
    )
    _save_figure(fig, "mixed_team_order_effect")


def _heatmap(data, ylabel: str, xlabel: str, title: str, filename: str) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    fig, ax = plt.subplots(figsize=(8.2, 5.6))
    sns.heatmap(data, annot=True, fmt=".1f", cmap="RdYlGn", vmin=0, vmax=100, center=50, ax=ax)
    ax.set_ylabel(ylabel)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    _save_figure(fig, filename)


def _ppo_learning_curve() -> None:
    import matplotlib.pyplot as plt
    import pandas as pd

    path = DERIVED_ROOT / "ppo_evaluation_metrics_clean.csv"
    if not path.exists() or path.stat().st_size == 0:
        return
    frame = pd.read_csv(path)
    history = frame[
        ((frame["phase"] == "baseline") & (frame["policy"] == "initial_actor"))
        | ((frame["phase"] == "validation") & (frame["policy"] == "current_actor"))
    ].copy()
    if history.empty:
        return

    fig, ax = plt.subplots(figsize=(9.2, 5.2))
    colors = {"advanced": "#b32822", "ranking": "#165b3a"}
    labels = {"advanced": "Napredni heuristički", "ranking": "Nadzirani model"}
    for opponent in ("advanced", "ranking"):
        subset = history[history["opponent"] == opponent].sort_values("games_completed")
        x = subset["games_completed"].to_numpy()
        y = (subset["win_rate"] * 100.0).to_numpy()
        ax.plot(
            x,
            y,
            marker="o",
            markersize=3.0,
            linewidth=1.5,
            color=colors[opponent],
            label=labels[opponent],
        )
        ax.fill_between(
            x,
            (subset["ci95_low"] * 100.0).to_numpy(),
            (subset["ci95_high"] * 100.0).to_numpy(),
            color=colors[opponent],
            alpha=0.10,
            linewidth=0,
        )

    final = frame[(frame["phase"] == "final_evaluation") & (frame["policy"] == "final_actor")]
    for opponent in ("advanced", "ranking"):
        subset = final[final["opponent"] == opponent]
        if subset.empty:
            continue
        row = subset.iloc[-1]
        ax.plot(
            [row["games_completed"]],
            [row["win_rate"] * 100.0],
            marker="x",
            markersize=5.0,
            markeredgewidth=1.2,
            linestyle="none",
            color=colors[opponent],
        )
    ax.axhline(50.0, color="#777777", linewidth=1, linestyle="--")
    ax.set_ylim(20.0, 80.0)
    ax.set_xlabel("Broj odigranih partija tijekom treniranja")
    ax.set_ylabel("Deterministička stopa pobjeda (%)")
    ax.set_title("Napredak PPO politike tijekom treniranja")
    ax.legend()
    _save_figure(fig, "ppo_learning_curve")


def _ppo_ablation_figure(output_root: Path) -> None:
    import matplotlib.pyplot as plt
    import pandas as pd

    path = suite_directory(output_root, "ppo-ablation") / "paired_ablation.csv"
    if not path.exists() or path.stat().st_size == 0:
        return
    frame = pd.read_csv(path)
    if frame.empty or int(frame.iloc[0]["paired_games"]) == 0:
        return
    row = frame.iloc[0]
    labels = ["Nadzirani model", "Nadzirani model + PPO"]
    values = [row["supervised_win_rate"] * 100.0, row["ppo_win_rate"] * 100.0]
    intervals = [wilson_interval(int(row["supervised_wins"]), int(row["paired_games"])),
                 wilson_interval(int(row["ppo_wins"]), int(row["paired_games"]))]
    errors = [
        [values[index] - intervals[index][0] * 100.0 for index in range(2)],
        [intervals[index][1] * 100.0 - values[index] for index in range(2)],
    ]
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.bar(labels, values, color=("#7d8a83", "#165b3a"), width=0.58)
    ax.errorbar(range(2), values, yerr=errors, fmt="none", ecolor="#17231d", capsize=4)
    ax.axhline(50.0, color="#777777", linewidth=1, linestyle="--")
    ax.set_ylim(0.0, 100.0)
    ax.set_ylabel("Stopa pobjeda protiv naprednog heurističkog agenta (%)")
    ax.set_title("Ablacija doprinosa PPO treniranja")
    _save_figure(fig, "ppo_ablation")


def _save_figure(fig, filename: str) -> None:
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIGURE_ROOT / f"{filename}.pdf", bbox_inches="tight")
    fig.savefig(FIGURE_ROOT / f"{filename}.png", dpi=220, bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    materialized = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not materialized:
        path.write_text("", encoding="utf-8")
        return
    fields = []
    for row in materialized:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(materialized)


def _mean(values: Iterable[float]) -> float:
    items = list(values)
    return sum(items) / len(items) if items else 0.0


def _bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes"}
