from __future__ import annotations

import math
import multiprocessing as mp
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Iterable

from brandi_dog.agents import AdvancedHeuristicAgent
from brandi_dog.agents.deep_learning_agent import DeepLearningAgent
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

from .config import PPOTrainingConfig
from .reward import WinRateReward
from .types import DecisionRecord, GameSpec, GameTrajectory, OpponentSpec
from .value_encoding import CentralValueEncoder


@dataclass(frozen=True)
class _PolicyChoice:
    action: object
    record: DecisionRecord | None


@dataclass(frozen=True)
class _RolloutTask:
    specs: tuple[GameSpec, ...]
    actor_state: dict
    config: PPOTrainingConfig


class SharedPolicyRuntime:
    """A CPU inference copy shared by both RL-controlled teammate seats."""

    def __init__(self, config: PPOTrainingConfig, actor_state: dict) -> None:
        if torch is None:
            raise ImportError("PyTorch is required for PPO rollouts")
        self.config = config
        self.delegate = DeepLearningAgent(
            seed=config.seed,
            weights_path=config.initial_model_path,
            device="cpu",
            encoder=config.encoder,
        )
        self.delegate.model.load_state_dict(
            {key: torch.as_tensor(value) for key, value in actor_state.items()}
        )
        self.delegate.model.eval()
        self.generator = torch.Generator(device="cpu")
        self.value_encoder = CentralValueEncoder()
        self.advanced_swap_agent = AdvancedHeuristicAgent(seed=config.seed)

    def reset(self, seed: int) -> None:
        self.generator.manual_seed(seed)
        self._reset_agent_rng(self.delegate, seed + 11)
        self.advanced_swap_agent.rng = random.Random(seed + 17)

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

        features = self.delegate._encode_live_actions(engine, state, actions)
        action_tensor = torch.tensor(features, dtype=torch.float32)
        with torch.no_grad():
            scores = self.delegate.model(self.delegate._empty_state.cpu(), action_tensor)
            distribution = torch.distributions.Categorical(logits=scores)
            if greedy:
                selected = int(torch.argmax(scores).cpu())
            else:
                probabilities = torch.softmax(scores, dim=0)
                selected = int(torch.multinomial(probabilities, 1, generator=self.generator).cpu()[0])
            old_log_prob = float(distribution.log_prob(torch.tensor(selected)).cpu())

        record = None
        if collect_decision:
            record = DecisionRecord(
                candidate_features=features,
                selected_index=selected,
                old_log_prob=old_log_prob,
                critic_features=self.value_encoder.encode(engine, state, state.play_current),
            )
        return _PolicyChoice(actions[selected], record)

    def choose_swap_action(self, engine: GameEngine, state: GameState):
        if self.config.swap_policy == "advanced":
            return self.advanced_swap_agent.select_action(engine, state)
        return self.delegate.fallback_agent.select_action(engine, state)

    @staticmethod
    def _reset_agent_rng(agent, seed: int) -> None:
        for offset, target in enumerate(
            (
                agent,
                getattr(agent, "fallback_agent", None),
                getattr(agent, "candidate_agent", None),
            )
        ):
            if target is not None and hasattr(target, "rng"):
                target.rng = random.Random(seed + offset)


class _OpponentFactory:
    def __init__(self, config: PPOTrainingConfig) -> None:
        self.config = config
        self.model_cache: dict[tuple[str, int], DeepLearningAgent] = {}

    def build(self, spec: OpponentSpec, players: tuple[PlayerId, PlayerId], seed: int) -> dict[PlayerId, object]:
        if spec.kind in {"ranking", "snapshot"}:
            path = spec.weights_path or self.config.initial_model_path
            result: dict[PlayerId, object] = {}
            for player in players:
                key = (path, int(player))
                agent = self.model_cache.get(key)
                if agent is None:
                    agent = DeepLearningAgent(
                        seed=seed + int(player),
                        weights_path=path,
                        device="cpu",
                        encoder=self.config.encoder,
                    )
                    self.model_cache[key] = agent
                SharedPolicyRuntime._reset_agent_rng(agent, seed + int(player) * 31)
                result[player] = agent
            return result

        style = spec.style if spec.kind == "variant" else "balanced"
        return {
            player: AdvancedHeuristicAgent(seed=seed + int(player) * 31, style=style)
            for player in players
        }


def collect_rollouts(
    specs: Iterable[GameSpec],
    actor_state: dict,
    config: PPOTrainingConfig,
) -> list[GameTrajectory]:
    ordered_specs = tuple(specs)
    if not ordered_specs:
        return []
    # Plain NumPy arrays avoid Torch's shared-storage file descriptors when the
    # state is sent to spawned workers. The actor is small, so copying is cheap.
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
    results: list[GameTrajectory] = []
    context = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=worker_count, mp_context=context) as executor:
        futures = [executor.submit(_run_rollout_task, task) for task in tasks]
        for future in as_completed(futures):
            results.extend(future.result())
    return sorted(results, key=lambda trajectory: trajectory.game_number)


def _run_rollout_task(task: _RolloutTask) -> list[GameTrajectory]:
    if torch is None:
        raise ImportError("PyTorch is required for PPO rollouts")
    torch.set_num_threads(task.config.torch_threads_per_worker)
    runtime = SharedPolicyRuntime(task.config, task.actor_state)
    opponent_factory = _OpponentFactory(task.config)
    reward = WinRateReward(
        gamma=task.config.gamma,
        shaping_scale=task.config.shaping_scale,
        win_reward=task.config.win_reward,
        loss_reward=task.config.loss_reward,
        capped_reward=task.config.capped_reward,
    )
    return [
        _run_game(spec, task.config, runtime, opponent_factory, reward)
        for spec in task.specs
    ]


def _run_game(
    spec: GameSpec,
    config: PPOTrainingConfig,
    runtime: SharedPolicyRuntime,
    opponent_factory: _OpponentFactory,
    reward: WinRateReward,
) -> GameTrajectory:
    engine = GameEngine(seed=spec.seed)
    state = engine.reset()
    rl_team = Team(spec.rl_team)
    rl_players = _team_players(rl_team)
    opponent_players = _team_players(Team.B if rl_team == Team.A else Team.A)
    opponents = opponent_factory.build(spec.opponent, opponent_players, spec.seed + 101)
    runtime.reset(spec.seed + 211)

    decisions: list[DecisionRecord] = []
    pending_record: DecisionRecord | None = None
    pending_state: GameState | None = None
    turns = 0
    rl_captures = 0
    opponent_captures = 0
    rl_discards = 0
    opponent_discards = 0
    rl_safe_sum = 0
    opponent_safe_sum = 0
    safe_observations = 0
    opponent_team = Team.B if rl_team == Team.A else Team.A

    while state.round_stage != RoundStage.GAME_OVER and turns < config.max_turns:
        stage_before_action = state.round_stage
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
                # Forced actions are part of the preceding decision's outcome.
                # Close that interval only when the policy faces another real
                # choice, otherwise terminal credit can be lost on a forced win.
                if pending_record is not None and pending_state is not None:
                    scored = reward.score_decision_transition(pending_state, state, rl_team, terminal=False)
                    _apply_reward(pending_record, scored)
                decisions.append(choice.record)
                pending_record = choice.record
                pending_state = state
        elif actor in rl_players:
            action = runtime.choose_swap_action(engine, state)
        else:
            action = opponents[actor].select_action(engine, state)
        next_state = engine.step(state, action)
        if stage_before_action == RoundStage.PLAY_LOOP:
            acting_team = team_of(actor)
            captures = _capture_count(state, next_state, acting_team)
            if acting_team == rl_team:
                rl_captures += captures
                rl_discards += int(isinstance(action, DiscardHandAction))
            else:
                opponent_captures += captures
                opponent_discards += int(isinstance(action, DiscardHandAction))
            rl_safe_sum += _safe_pawn_count(next_state, rl_team)
            opponent_safe_sum += _safe_pawn_count(next_state, opponent_team)
            safe_observations += 1
        state = next_state
        turns += 1

    capped = state.round_stage != RoundStage.GAME_OVER
    if pending_record is not None and pending_state is not None:
        scored = reward.score_decision_transition(
            pending_state,
            state,
            rl_team,
            terminal=True,
            capped=capped,
        )
        _apply_reward(pending_record, scored)

    return GameTrajectory(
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
        final_rl_safe_pawns=_safe_pawn_count(state, rl_team),
        final_opponent_safe_pawns=_safe_pawn_count(state, opponent_team),
    )


def _apply_reward(record: DecisionRecord, scored) -> None:
    record.reward = scored.total
    record.terminal_reward = scored.terminal
    record.shaping_reward = scored.shaping


def _team_players(team: Team) -> tuple[PlayerId, PlayerId]:
    if team == Team.A:
        return PlayerId.A1, PlayerId.A2
    return PlayerId.B1, PlayerId.B2


def _capture_count(before: GameState, after: GameState, acting_team: Team) -> int:
    captures = 0
    for index, (before_position, after_position) in enumerate(zip(before.pawn_positions, after.pawn_positions)):
        owner = PlayerId(index // 4)
        if team_of(owner) == acting_team:
            continue
        if before_position.kind != PositionKind.BASE and after_position.kind == PositionKind.BASE:
            captures += 1
    return captures


def _safe_pawn_count(state: GameState, team: Team) -> int:
    return sum(
        get_pawn_position(state, pawn).kind == PositionKind.SAFE
        for player in TEAM_PLAYERS[team]
        for pawn in player_pawns(player)
    )
