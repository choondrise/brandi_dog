from __future__ import annotations

import math
import random
from typing import Iterable, Sequence


def wilson_interval(wins: int, games: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if games <= 0:
        return 0.0, 0.0
    proportion = wins / games
    denominator = 1.0 + (z * z) / games
    center = (proportion + (z * z) / (2.0 * games)) / denominator
    margin = (
        z
        * math.sqrt((proportion * (1.0 - proportion) / games) + (z * z) / (4.0 * games * games))
        / denominator
    )
    return max(0.0, center - margin), min(1.0, center + margin)


def percentile_interval(
    values: Sequence[float],
    statistic="mean",
    samples: int = 10_000,
    seed: int = 1,
) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    if len(values) == 1:
        return float(values[0]), float(values[0])
    function = _statistic(statistic)
    rng = random.Random(seed)
    estimates = []
    count = len(values)
    for _ in range(samples):
        draw = [values[rng.randrange(count)] for _ in range(count)]
        estimates.append(function(draw))
    estimates.sort()
    return _quantile_sorted(estimates, 0.025), _quantile_sorted(estimates, 0.975)


def bootstrap_mean_interval(
    values: Sequence[float],
    samples: int = 2_000,
    seed: int = 1,
    batch_size: int = 256,
) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    if len(values) == 1:
        return float(values[0]), float(values[0])

    import numpy as np

    data = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    estimates = []
    remaining = samples
    while remaining:
        batch = min(batch_size, remaining)
        indexes = rng.integers(0, len(data), size=(batch, len(data)))
        estimates.append(data[indexes].mean(axis=1))
        remaining -= batch
    distribution = np.concatenate(estimates)
    low, high = np.quantile(distribution, (0.025, 0.975))
    return float(low), float(high)


def paired_win_difference(
    left: dict[int, bool],
    right: dict[int, bool],
    samples: int = 10_000,
    seed: int = 1,
) -> dict[str, float | int]:
    common = sorted(set(left).intersection(right))
    if not common:
        return {"pairs": 0, "difference": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    differences = [float(left[key]) - float(right[key]) for key in common]
    low, high = percentile_interval(differences, samples=samples, seed=seed)
    return {
        "pairs": len(common),
        "difference": sum(differences) / len(differences),
        "ci95_low": low,
        "ci95_high": high,
    }


def mcnemar_exact(left: dict[int, bool], right: dict[int, bool]) -> dict[str, float | int]:
    common = set(left).intersection(right)
    left_only = sum(left[key] and not right[key] for key in common)
    right_only = sum(right[key] and not left[key] for key in common)
    discordant = left_only + right_only
    if discordant == 0:
        p_value = 1.0
    else:
        from scipy.stats import binomtest

        p_value = float(binomtest(min(left_only, right_only), discordant, 0.5, alternative="two-sided").pvalue)
    return {
        "pairs": len(common),
        "left_only_wins": left_only,
        "right_only_wins": right_only,
        "p_value": p_value,
    }


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    count = len(p_values)
    order = sorted(range(count), key=lambda index: p_values[index])
    adjusted = [1.0 for _ in p_values]
    running = 0.0
    for rank, index in enumerate(order):
        candidate = min(1.0, (count - rank) * float(p_values[index]))
        running = max(running, candidate)
        adjusted[index] = running
    return adjusted


def bradley_terry_ratings(
    matches: Iterable[tuple[str, str, bool]],
    bootstrap_samples: int = 500,
    seed: int = 1,
) -> list[dict[str, float | str]]:
    rows = list(matches)
    names = sorted({name for left, right, _ in rows for name in (left, right)})
    if len(names) < 2 or not rows:
        return []
    scores = _fit_bradley_terry(rows, names)
    rng = random.Random(seed)
    bootstrapped = {name: [] for name in names}
    for _ in range(bootstrap_samples):
        sample = [rows[rng.randrange(len(rows))] for _ in rows]
        fitted = _fit_bradley_terry(sample, names)
        for name in names:
            bootstrapped[name].append(fitted[name])
    result = []
    for name in names:
        values = sorted(bootstrapped[name])
        result.append(
            {
                "agent": name,
                "rating": scores[name],
                "ci95_low": _quantile_sorted(values, 0.025),
                "ci95_high": _quantile_sorted(values, 0.975),
            }
        )
    return sorted(result, key=lambda row: float(row["rating"]), reverse=True)


def _fit_bradley_terry(matches: Sequence[tuple[str, str, bool]], names: Sequence[str]) -> dict[str, float]:
    import numpy as np
    from scipy.optimize import minimize

    reference = names[0]
    free_names = list(names[1:])
    index = {name: position for position, name in enumerate(free_names)}
    pair_counts: dict[tuple[str, str], list[int]] = {}
    for left, right, left_won in matches:
        first, second = sorted((left, right))
        first_won = left_won if left == first else not left_won
        counts = pair_counts.setdefault((first, second), [0, 0])
        counts[0 if first_won else 1] += 1

    def objective(parameters):
        ratings = {reference: 0.0, **{name: parameters[index[name]] for name in free_names}}
        loss = 0.0
        for (left, right), (left_wins, right_wins) in pair_counts.items():
            delta = ratings[left] - ratings[right]
            probability = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, delta))))
            probability = min(1.0 - 1e-12, max(1e-12, probability))
            # Jeffreys correction keeps estimates finite when one agent wins
            # every observed game in a pairing.
            loss -= (left_wins + 0.5) * math.log(probability)
            loss -= (right_wins + 0.5) * math.log(1.0 - probability)
        loss += 1e-8 * float(np.dot(parameters, parameters))
        return loss

    fitted = minimize(objective, np.zeros(len(free_names)), method="L-BFGS-B")
    raw = {reference: 0.0, **{name: float(fitted.x[index[name]]) for name in free_names}}
    mean = sum(raw.values()) / len(raw)
    elo_scale = 400.0 / math.log(10.0)
    return {name: (value - mean) * elo_scale for name, value in raw.items()}


def _statistic(name):
    if callable(name):
        return name
    if name == "median":
        return median
    return lambda values: sum(values) / len(values)


def median(values: Sequence[float]) -> float:
    ordered = sorted(values)
    return _quantile_sorted(ordered, 0.5)


def quantile(values: Sequence[float], probability: float) -> float:
    if not values:
        return 0.0
    return _quantile_sorted(sorted(values), probability)


def _quantile_sorted(values: Sequence[float], probability: float) -> float:
    if not values:
        return 0.0
    position = (len(values) - 1) * probability
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return float(values[lower])
    weight = position - lower
    return float(values[lower] * (1.0 - weight) + values[upper] * weight)
