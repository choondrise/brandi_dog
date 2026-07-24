from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot PPO ranking validation win rates.")
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("Install matplotlib to create the learning-curve plot") from exc

    evaluation_path = args.run_dir / "evaluation_metrics.csv"
    grouped: dict[str, list[dict[str, float]]] = defaultdict(list)
    final_rows: list[dict[str, float | str]] = []
    with evaluation_path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            parsed = {
                "games": float(row["games_completed"]),
                "win_rate": float(row["win_rate"]),
                "low": float(row["ci95_low"]),
                "high": float(row["ci95_high"]),
            }
            if row.get("phase") == "final_evaluation":
                final_rows.append(
                    {
                        **parsed,
                        "opponent": row["opponent"],
                        "policy": row.get("policy") or "final_actor",
                    }
                )
            else:
                grouped[row["opponent"]].append(parsed)

    figure, axis = plt.subplots(figsize=(10, 5.5))
    colors = {"advanced": "#176b45", "ranking": "#b32822"}
    for opponent, rows in sorted(grouped.items()):
        rows.sort(key=lambda item: item["games"])
        x = [item["games"] for item in rows]
        y = [item["win_rate"] * 100.0 for item in rows]
        low = [item["low"] * 100.0 for item in rows]
        high = [item["high"] * 100.0 for item in rows]
        color = colors.get(opponent)
        axis.plot(
            x,
            y,
            marker="o",
            markersize=3.375,
            linewidth=2,
            label=f"vs {opponent}",
            color=color,
        )
        axis.fill_between(x, low, high, alpha=0.14, color=color)
    for row in final_rows:
        opponent = str(row["opponent"])
        policy = str(row["policy"])
        if policy != "final_actor":
            continue
        axis.plot(
            [float(row["games"])],
            [float(row["win_rate"]) * 100.0],
            marker="X",
            markersize=3.9375,
            linestyle="none",
            color=colors.get(opponent),
            label=f"{policy.replace('_', ' ')} vs {opponent} (test)",
        )
    axis.axhline(50.0, color="#666666", linestyle="--", linewidth=1, label="50%")
    axis.axhline(65.0, color="#d49a00", linestyle=":", linewidth=1.5, label="65% target")
    axis.set_xlabel("Training games")
    axis.set_ylabel("Greedy validation win rate (%)")
    axis.set_ylim(20, 80)
    axis.grid(alpha=0.2)
    axis.legend()
    figure.tight_layout()
    output = args.output or args.run_dir / "learning_curve.png"
    figure.savefig(output, dpi=180)
    print(output)


if __name__ == "__main__":
    main()
