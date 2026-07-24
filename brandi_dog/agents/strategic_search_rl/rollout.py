from __future__ import annotations

import math
import multiprocessing as mp
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Iterable

from brandi_dog.agents import AdvancedHeuristicAgent
from brandi_dog.agents.deep_learning_agent import DeepLearningAgent
from brandi_dog.agents.ppo_ranking.types import GameSpec, OpponentSpec
from brandi_dog.agents.ppo_ranking.value_encoding import CentralValueEncoder
from brandi_dog.agents.supervised_learning.model import torch
from brandi_dog.engine.actions import DiscardHandAction
from brandi_dog.engine.engine import GameEngine
from brandi_dog.engine.state import (
    TEAM_PLAYERS,
    GameState,
    PlayerId,
    PositionKind,
    RoundStage,
    Team,
    active_swap_player,
    get_pawn_position,
    player_pawns,
    team_of,
)

from .agent import StrategicSearchRLAgent
from .config import StrategicPPOConfig
from .reward import StrategicPotentialReward
from .search import _reset_agent_rng
from .types import StrategicDecisionRecord, StrategicGameTrajectory


@dataclass(frozen=True)
class _PolicyChoice:
    action: object
    record: StrategicDecisionRecord | None


@dataclass(frozen=True)
class _RolloutTask:
    specs: tuple[GameSpec, ...]
    actor_state: dict
    config: StrategicPPOConfig


class StrategicSharedPolicyRuntime:
    def __init__(self, config: StrategicPPOConfig, actor_state: dict) -> None:
        if torch is None:
            raise ImportError("PyTorch is required for strategic PPO rollouts")
        self.config = config
        self.delegate = StrategicSearchRLAgent(
            seed=config.seed,
            weights_path=config.initial_model_path,
            device="cpu",
            encoder="v2",
        )
        self.delegate.model.load_state_dict({key: torch.as_tensor(value) for key, value in actor_state.items()})
        self.delegate.model.eval()
        self.generator = torch.Generator(device="cpu")
        self.value_encoder = CentralValueEncoder()
        self.swap_agent = AdvancedHeuristicAgent(seed=config.seed)

    def reset(self, seed: int) -> None:
        self.generator.manual_seed(seed)
        _reset_agent_rng(self.delegate, seed + 11)
        self.swap_agent.rng = random.Random(seed + 17)

    def choose_play_action(
        self,
        engine: GameEngine,
        state: GameState,
        greedy: bool,
        collect_decision: bool,
    ) -> _PolicyChoice:
        actions = self.delegate._candidate_actions(engine, state)
        if not actions:
            return _PolicyChoice(self.delegate.fallback_agent.select_action(engine, state), None)
        if len(actions) == 1:
            return _PolicyChoice(actions[0], None)

        features = self.delegate.encode_actions(engine, state, actions)
        action_tensor = torch.tensor(features, dtype=torch.float32)
        with torch.no_grad():
            scores = self.delegate.model(self.delegate._empty_state.cpu(), action_tensor)
            distribution = torch.distributions.Categorical(logits=scores)
            if greedy:
                selected = int(torch.argmax(scores).cpu())
            else:
                probabilities = torch.softmax(scores, dim=0)
                selected = int(torch.multinomial(probabilities, 1, generator=self.generator).cpu()[0])
            old_log_probability = float(distribution.log_prob(torch.tensor(selected)).cpu())

        record = None
        if collect_decision:
            record = StrategicDecisionRecord(
                candidate_features=features,
                selected_index=selected,
                old_log_prob=old_log_probability,
                critic_features=self.value_encoder.encode(engine, state, state.play_current),
            )
        return _PolicyChoice(actions[selected], record)

    def choose_swap_action(self, engine: GameEngine, state: GameState):
        return self.swap_agent.select_action(engine, state)


class _OpponentFactory:
    def __init__(self, config: StrategicPPOConfig) -> None:
        self.config = config
        self.cache: dict[tuple[str, str, int], object] = {}

    def build(self, spec: OpponentSpec, players: tuple[PlayerId, PlayerId], seed: int) -> dict[PlayerId, object]:
        result: dict[PlayerId, object] = {}
        for player in players:
            if spec.kind == "advanced":
                result[player] = AdvancedHeuristicAgent(seed=seed + int(player) * 31, style="balanced")
                continue
            path = spec.weights_path or self.config.baseline_model_path
            key = (spec.kind, path, int(player))
            agent = self.cache.get(key)
            if agent is None:
                agent_class = StrategicSearchRLAgent if spec.kind == "snapshot" else DeepLearningAgent
                agent = agent_class(
                    seed=seed + int(player),
                    weights_path=path,
                    device="cpu",
                    encoder="v2",
                )
                self.cache[key] = agent
            _reset_agent_rng(agent, seed + int(player) * 31)
            result[player] = agent
        return result


def collect_strategic_rollouts(
    specs: Iterable[GameSpec],
    actor_state: dict,
    config: StrategicPPOConfig,
) -> list[StrategicGameTrajectory]:
    ordered_specs = tuple(specs)
    if not ordered_specs:
        return []
    cpu_state = {
        key: value.detach().cpu().numpy().copy()
        for key, value in actor_state.items()
    }
    worker_count = min(config.rollout_workers, len(ordered_specs))
    if worker_count == 1:
        return _run_rollout_task(_RolloutTask(ordered_specs, cpu_state, config))

    chunk_size = math.ceil(len(ordered_specs) / worker_count)
    tasks = [
        _RolloutTask(ordered_specs[start : start + chunk_size], cpu_state, config)
        for start in range(0, len(ordered_specs), chunk_size)
    ]
    trajectories: list[StrategicGameTrajectory] = []
    context = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=worker_count, mp_context=context) as executor:
        futures = [executor.submit(_run_rollout_task, task) for task in tasks]
        for future in as_completed(futures):
            trajectories.extend(future.result())
    return sorted(trajectories, key=lambda trajectory: trajectory.game_number)


def _run_rollout_task(task: _RolloutTask) -> list[StrategicGameTrajectory]:
    if torch is None:
        raise ImportError("PyTorch is required for strategic PPO rollouts")
    torch.set_num_threads(task.config.torch_threads_per_worker)
    runtime = StrategicSharedPolicyRuntime(task.config, task.actor_state)
    opponents = _OpponentFactory(task.config)
    reward = StrategicPotentialReward(
        gamma=task.config.gamma,
        shaping_scale=task.config.shaping_scale,
        win_reward=task.config.win_reward,
        loss_reward=task.config.loss_reward,
        capped_reward=task.config.capped_reward,
    )
    return [_run_game(spec, task.config, runtime, opponents, reward) for spec in task.specs]


def _run_game(
    spec: GameSpec,
    config: StrategicPPOConfig,
    runtime: StrategicSharedPolicyRuntime,
    opponent_factory: _OpponentFactory,
    reward: StrategicPotentialReward,
) -> StrategicGameTrajectory:
    engine = GameEngine(seed=spec.seed)
    state = engine.reset()
    rl_team = Team(spec.rl_team)
    opponent_team = Team.B if rl_team == Team.A else Team.A
    rl_players = TEAM_PLAYERS[rl_team]
    opponents = opponent_factory.build(spec.opponent, TEAM_PLAYERS[opponent_team], spec.seed + 101)
    runtime.reset(spec.seed + 211)

    decisions: list[StrategicDecisionRecord] = []
    pending_record: StrategicDecisionRecord | None = None
    pending_state: GameState | None = None
    reward_components = {name: 0.0 for name in ("safe_pawns", "active_pawns", "safe_depth", "safe_ready", "track_quality")}
    turns = 0
    rl_captures = 0
    opponent_captures = 0
    rl_discards = 0
    opponent_discards = 0
    rl_safe_sum = 0
    opponent_safe_sum = 0
    safe_observations = 0

    while state.round_stage != RoundStage.GAME_OVER and turns < config.max_turns:
        stage_before = state.round_stage
        actor = state.play_current if state.round_stage == RoundStage.PLAY_LOOP else active_swap_player(state)
        if state.round_stage == RoundStage.PLAY_LOOP and actor in rl_players:
            choice = runtime.choose_play_action(
                engine,
                state,
                greedy=spec.greedy,
                collect_decision=spec.collect_decisions,
            )
            action = choice.action
            if choice.record is not None:
                if pending_record is not None and pending_state is not None:
                    scored = reward.score_transition(pending_state, state, rl_team, terminal=False)
                    _apply_reward(pending_record, scored, reward_components)
                decisions.append(choice.record)
                pending_record = choice.record
                pending_state = state
        elif actor in rl_players:
            action = runtime.choose_swap_action(engine, state)
        else:
            action = opponents[actor].select_action(engine, state)

        next_state = engine.step(state, action)
        if stage_before == RoundStage.PLAY_LOOP:
            acting_team = team_of(actor)
            captures = _capture_count(state, next_state, acting_team)
            if acting_team == rl_team:
                rl_captures += captures
                rl_discards += int(isinstance(action, DiscardHandAction))
            else:
                opponent_captures += captures
                opponent_discards += int(isinstance(action, DiscardHandAction))
            rl_safe_sum += _safe_count(next_state, rl_team)
            opponent_safe_sum += _safe_count(next_state, opponent_team)
            safe_observations += 1
        state = next_state
        turns += 1

    capped = state.round_stage != RoundStage.GAME_OVER
    if pending_record is not None and pending_state is not None:
        scored = reward.score_transition(pending_state, state, rl_team, terminal=True, capped=capped)
        _apply_reward(pending_record, scored, reward_components)

    return StrategicGameTrajectory(
        game_number=spec.game_number,
        seed=spec.seed,
        rl_team=rl_team.value,
        opponent_kind=spec.opponent.kind,
        phase=spec.phase,
        winner=None if state.winner is None else state.winner.value,
        game_length=turns,
        capped=capped,
        decisions=decisions,
        rl_captures=rl_captures,
        opponent_captures=opponent_captures,
        rl_discards=rl_discards,
        opponent_discards=opponent_discards,
        average_rl_safe_pawns=rl_safe_sum / max(1, safe_observations),
        average_opponent_safe_pawns=opponent_safe_sum / max(1, safe_observations),
        final_rl_safe_pawns=_safe_count(state, rl_team),
        final_opponent_safe_pawns=_safe_count(state, opponent_team),
        reward_components=reward_components,
    )


def _apply_reward(record: StrategicDecisionRecord, scored, totals: dict[str, float]) -> None:
    record.reward = scored.total
    record.terminal_reward = scored.terminal
    record.shaping_reward = scored.shaping
    record.shaping_components = scored.component_deltas
    for name, value in scored.component_deltas.items():
        totals[name] += value


def _capture_count(before: GameState, after: GameState, acting_team: Team) -> int:
    captures = 0
    for index, (before_position, after_position) in enumerate(zip(before.pawn_positions, after.pawn_positions)):
        owner = PlayerId(index // 4)
        if team_of(owner) == acting_team:
            continue
        if before_position.kind != PositionKind.BASE and after_position.kind == PositionKind.BASE:
            captures += 1
    return captures


def _safe_count(state: GameState, team: Team) -> int:
    return sum(
        get_pawn_position(state, pawn).kind == PositionKind.SAFE
        for player in TEAM_PLAYERS[team]
        for pawn in player_pawns(player)
    )
