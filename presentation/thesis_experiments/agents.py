from __future__ import annotations

import os
from pathlib import Path

from brandi_dog.agents import AdvancedHeuristicAgent, ImperfectInformationMonteCarloAgent, RandomLegalAgent
from brandi_dog.agents.deep_learning_agent import DeepLearningAgent

from .models import AgentSpec, agent_option


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PPO_WEIGHTS = Path(
    os.environ.get(
        "BRANDI_THESIS_PPO_WEIGHTS",
        ROOT / "runs" / "ppo_ranking_v2_seed1" / "checkpoints" / "actor_final.pt",
    )
)
DEFAULT_RANKING_WEIGHTS = Path(
    os.environ.get(
        "BRANDI_THESIS_RANKING_WEIGHTS",
        ROOT / "data" / "datasets" / "imitation_v2" / "ranking_model_v2.pt",
    )
)


def build_agent(spec: AgentSpec, seed: int):
    if spec.kind == "random":
        return RandomLegalAgent(seed=seed)
    if spec.kind == "heuristic":
        return AdvancedHeuristicAgent(seed=seed, style=str(agent_option(spec, "style", "balanced")))
    if spec.kind == "monte_carlo":
        rollout_policy = str(agent_option(spec, "rollout_policy", "advanced_heuristic"))
        if rollout_policy == "ppo":
            os.environ.setdefault("BRANDI_PPO_ROLLOUT_DEVICE", "cpu")
            os.environ.setdefault("BRANDI_PPO_ROLLOUT_WEIGHTS", str(DEFAULT_PPO_WEIGHTS))
        return ImperfectInformationMonteCarloAgent(
            seed=seed,
            top_k=int(agent_option(spec, "top_k", 3)),
            rollouts_per_action=int(agent_option(spec, "rollouts_per_action", 2)),
            rollout_policy=rollout_policy,
            rollout_workers=1,
            swap_policy=str(agent_option(spec, "swap_policy", "advanced_heuristic")),
        )
    if spec.kind in {"ppo", "ranking"}:
        default_path = DEFAULT_PPO_WEIGHTS if spec.kind == "ppo" else DEFAULT_RANKING_WEIGHTS
        return DeepLearningAgent(
            seed=seed,
            weights_path=str(agent_option(spec, "weights_path", default_path)),
            device="cpu",
            encoder="v2",
        )
    raise ValueError(f"Unknown thesis agent kind: {spec.kind}")


def required_paths() -> tuple[Path, ...]:
    return tuple(required_artifacts().values())


def required_artifacts() -> dict[str, Path]:
    return {
        "ppo_actor": DEFAULT_PPO_WEIGHTS,
        "supervised_ranking_model": DEFAULT_RANKING_WEIGHTS,
    }
