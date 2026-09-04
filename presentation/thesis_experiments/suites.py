from __future__ import annotations

from itertools import combinations

from .models import AgentSpec, ExperimentCell, ExperimentSuite, TeamSpec


SUITE_NAMES = (
    "ppo-ablation",
    "main-agents",
    "mixed-teams",
    "mc-rollout-policy",
    "mc-budget",
    "mc-latency",
)


def _agent(kind: str, label: str, **options) -> AgentSpec:
    return AgentSpec(kind=kind, label=label, options=options)


RANDOM = _agent("random", "Nasumični")
HEURISTIC = _agent("heuristic", "Heuristički", style="balanced")
PPO = _agent("ppo", "PPO")
RANKING = _agent("ranking", "Nadzirani")


def monte_carlo(
    *,
    top_k: int = 3,
    rollouts_per_action: int = 2,
    rollout_policy: str = "advanced_heuristic",
) -> AgentSpec:
    return _agent(
        "monte_carlo",
        "Monte Carlo",
        top_k=top_k,
        rollouts_per_action=rollouts_per_action,
        rollout_policy=rollout_policy,
    )


def team(first: AgentSpec, second: AgentSpec, label: str | None = None) -> TeamSpec:
    return TeamSpec(first=first, second=second, label=label or f"{first.label} + {second.label}")


def build_suite(name: str, smoke: bool = False) -> ExperimentSuite:
    builders = {
        "ppo-ablation": _ppo_ablation,
        "main-agents": _main_agents,
        "mixed-teams": _mixed_teams,
        "mc-rollout-policy": _mc_rollout_policy,
        "mc-budget": _mc_budget,
        "mc-latency": _mc_latency,
    }
    if name not in builders:
        raise ValueError(f"Unknown suite {name!r}; expected one of {', '.join(SUITE_NAMES)}")
    suite = builders[name]()
    if not smoke:
        return suite
    cells = tuple(
        ExperimentCell(
            cell_id=cell.cell_id,
            label=cell.label,
            team_x=cell.team_x,
            team_y=cell.team_y,
            games=1,
            seed_offset=cell.seed_offset,
            max_turns=min(20, cell.max_turns),
            capture_latencies=cell.capture_latencies,
            tags=cell.tags,
        )
        for cell in suite.cells
    )
    return ExperimentSuite(
        name=f"{suite.name}-smoke",
        description=f"Smoke validation for {suite.description}",
        root_seed=suite.root_seed,
        cells=cells,
    )


def _ppo_ablation() -> ExperimentSuite:
    supervised = ExperimentCell(
        cell_id="ranking_vs_heuristic",
        label="Nadzirani model protiv heurističkog agenta",
        team_x=team(RANKING, RANKING, "Nadzirani + nadzirani"),
        team_y=team(HEURISTIC, HEURISTIC, "Heuristički + heuristički"),
        games=2_000,
        # GameTask adds root_seed (1), matching the PPO final-test formula.
        seed_offset=20_000_000,
        tags={"family": "ppo_ablation"},
    )
    ppo = ExperimentCell(
        cell_id="ppo_vs_heuristic",
        label="PPO model protiv heurističkog agenta",
        team_x=team(PPO, PPO, "PPO + PPO"),
        team_y=team(HEURISTIC, HEURISTIC, "Heuristički + heuristički"),
        games=2_000,
        # Match the supervised cell exactly so outcomes can be paired by seed.
        seed_offset=20_000_000,
        tags={"family": "ppo_ablation"},
    )
    return ExperimentSuite(
        name="ppo-ablation",
        description="Paired comparison of the supervised and PPO policies against the heuristic agent.",
        root_seed=1,
        cells=(supervised, ppo),
    )


def legacy_ppo_ablation_suite() -> ExperimentSuite:
    """Return the exact one-cell design used before the paired rework extension."""
    current = _ppo_ablation()
    return ExperimentSuite(
        name=current.name,
        description="Independent-test comparison of the supervised and PPO policies.",
        root_seed=current.root_seed,
        cells=(current.cells[0],),
    )


def _main_agents() -> ExperimentSuite:
    agents = (
        ("random", RANDOM),
        ("heuristic", HEURISTIC),
        ("monte_carlo", monte_carlo()),
        ("ppo", PPO),
    )
    cells = []
    for (left_id, left), (right_id, right) in combinations(agents, 2):
        cells.append(
            ExperimentCell(
                cell_id=f"{left_id}_vs_{right_id}",
                label=f"{left.label} protiv {right.label}",
                team_x=team(left, left),
                team_y=team(right, right),
                games=1_000,
                seed_offset=30_000_000,
                tags={"family": "main_pairwise", "agent_x": left_id, "agent_y": right_id},
            )
        )
    cells.append(
        ExperimentCell(
            cell_id="random_mirror",
            label="Nasumični agent protiv nasumičnog agenta",
            team_x=team(RANDOM, RANDOM),
            team_y=team(RANDOM, RANDOM),
            games=200,
            seed_offset=31_000_000,
            max_turns=5_000,
            tags={"family": "calibration"},
        )
    )
    return ExperimentSuite(
        name="main-agents",
        description="Pairwise homogeneous-team comparison of the four thesis agents.",
        root_seed=1,
        cells=tuple(cells),
    )


def _mixed_teams() -> ExperimentSuite:
    mc = monte_carlo()
    compositions = (
        ("hh", team(HEURISTIC, HEURISTIC, "HH")),
        ("mm", team(mc, mc, "MM")),
        ("pp", team(PPO, PPO, "PP")),
        ("hm", team(HEURISTIC, mc, "HM")),
        ("hp", team(HEURISTIC, PPO, "HP")),
        ("mp", team(mc, PPO, "MP")),
    )
    cells = tuple(
        ExperimentCell(
            cell_id=f"{left_id}_vs_{right_id}",
            label=f"{left.label} protiv {right.label}",
            team_x=left,
            team_y=right,
            games=250,
            seed_offset=40_000_000,
            tags={"family": "mixed_teams", "composition_x": left_id, "composition_y": right_id},
        )
        for (left_id, left), (right_id, right) in combinations(compositions, 2)
    )
    return ExperimentSuite(
        name="mixed-teams",
        description="Complete comparison of homogeneous and mixed H/M/P team compositions.",
        root_seed=1,
        cells=cells,
    )


def _mc_rollout_policy() -> ExperimentSuite:
    policies = (
        ("random", "Nasumična", "random"),
        ("advanced", "Napredna heuristička", "advanced_heuristic"),
        ("ppo", "PPO", "ppo"),
    )
    opponents = (
        ("random", team(RANDOM, RANDOM)),
        ("heuristic", team(HEURISTIC, HEURISTIC)),
        ("ppo", team(PPO, PPO)),
    )
    cells = []
    for policy_id, policy_label, policy in policies:
        controlled = team(
            monte_carlo(rollout_policy=policy),
            HEURISTIC,
            f"Monte Carlo ({policy_label}) + heuristički",
        )
        for opponent_id, opponent in opponents:
            cells.append(
                ExperimentCell(
                    cell_id=f"{policy_id}_vs_{opponent_id}",
                    label=f"{policy_label} rollout protiv {opponent.label}",
                    team_x=controlled,
                    team_y=opponent,
                    games=250,
                    seed_offset=50_000_000,
                    tags={
                        "family": "mc_rollout_policy",
                        "rollout_policy": policy,
                        "actual_opponent": opponent_id,
                    },
                )
            )
    return ExperimentSuite(
        name="mc-rollout-policy",
        description="Random, advanced-heuristic, and PPO Monte Carlo rollout policies against three actual opponents.",
        root_seed=1,
        cells=tuple(cells),
    )


MC_BUDGETS = (
    (1, 1),
    (2, 1),
    (2, 2),
    (2, 4),
    (3, 1),
    (3, 2),
    (3, 4),
    (5, 1),
    (5, 2),
    (5, 4),
)


def _budget_cells(games: int, seed_offset: int, capture_latencies: bool) -> tuple[ExperimentCell, ...]:
    cells = []
    for top_k, rollouts in MC_BUDGETS:
        mc = monte_carlo(top_k=top_k, rollouts_per_action=rollouts)
        cells.append(
            ExperimentCell(
                cell_id=f"top{top_k}_rollouts{rollouts}",
                label=f"top_k={top_k}, rolloutovi={rollouts}",
                team_x=team(mc, HEURISTIC, "Monte Carlo + heuristički"),
                team_y=team(HEURISTIC, HEURISTIC),
                games=games,
                seed_offset=seed_offset,
                capture_latencies=capture_latencies,
                tags={"family": "mc_budget", "top_k": top_k, "rollouts_per_action": rollouts},
            )
        )
    return tuple(cells)


def _mc_budget() -> ExperimentSuite:
    return ExperimentSuite(
        name="mc-budget",
        description="Quality sensitivity to top-k and rollout counts.",
        root_seed=1,
        cells=_budget_cells(games=200, seed_offset=60_000_000, capture_latencies=False),
    )


def _mc_latency() -> ExperimentSuite:
    return ExperimentSuite(
        name="mc-latency",
        description="Sequential latency benchmark for Monte Carlo search budgets.",
        root_seed=1,
        cells=_budget_cells(games=5, seed_offset=70_000_000, capture_latencies=True),
    )
