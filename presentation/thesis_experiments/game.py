from __future__ import annotations

import random
import time
from typing import Any

from brandi_dog.agents.supervised_learning.model import torch
from brandi_dog.engine.actions import DiscardHandAction, SkipTurnAction
from brandi_dog.engine.engine import GameEngine
from brandi_dog.engine.state import (
    TEAM_PLAYERS,
    PlayerId,
    PositionKind,
    RoundStage,
    Team,
    active_swap_player,
    get_pawn_position,
    index_to_pawn,
    pawn_safe_entry_ready,
    player_pawns,
    team_of,
)

from .agents import build_agent
from .models import AgentTiming, GameTask, TeamCounters


def run_game_task(task: GameTask) -> dict[str, Any]:
    if torch is not None:
        torch.set_num_threads(1)

    assignment = _assignment(task)
    agents = _build_agents(task, assignment)
    engine = GameEngine(seed=task.game_seed)
    state = engine.reset()
    counters = {Team.A: TeamCounters(), Team.B: TeamCounters()}
    agent_timings = {player: AgentTiming() for player in assignment["agents_by_player"]}
    turns = 0

    try:
        while state.round_stage != RoundStage.GAME_OVER and turns < task.cell.max_turns:
            stage = state.round_stage
            actor = state.play_current if stage == RoundStage.PLAY_LOOP else active_swap_player(state)
            acting_team = team_of(actor)
            started = time.perf_counter()
            action = agents[actor].select_action(engine, state)
            elapsed = time.perf_counter() - started

            counter = counters[acting_team]
            counter.record_latency(elapsed, task.cell.capture_latencies)
            agent_timings[actor].record(
                elapsed,
                is_play=stage == RoundStage.PLAY_LOOP,
                capture_samples=task.cell.capture_latencies,
            )
            if stage == RoundStage.PLAY_LOOP:
                counter.play_decisions += 1
                if isinstance(action, DiscardHandAction):
                    counter.discards += 1
                elif isinstance(action, SkipTurnAction):
                    counter.skips += 1
                elif type(action).__name__.startswith("Play"):
                    counter.cards_played += 1
            else:
                counter.swap_decisions += 1

            next_state = engine.step(state, action)
            transition = _transition_metrics(state, next_state, acting_team)
            counter.captures += transition["captures"]
            counter.friendly_returns += transition["friendly_returns"]
            counter.safe_entries += transition["safe_entries"]
            counter.base_entries += transition["base_entries"]

            for observed_team in (Team.A, Team.B):
                safe, track, ready = _board_counts(next_state, observed_team)
                counters[observed_team].observe_board(safe, track, ready)
            state = next_state
            turns += 1
    finally:
        for agent in {id(agent): agent for agent in agents.values()}.values():
            shutdown = getattr(agent, "shutdown", None)
            if callable(shutdown):
                shutdown()

    capped = state.round_stage != RoundStage.GAME_OVER
    winner_side = None if capped or state.winner is None else state.winner.value
    side_x = assignment["side_x"]
    x_won = None if winner_side is None else winner_side == side_x.value
    side_payloads = {}
    for side in (Team.A, Team.B):
        safe, track, ready = _board_counts(state, side)
        side_payloads[side.value] = counters[side].payload(safe, track, ready)

    side_y = Team.B if side_x == Team.A else Team.A
    agent_payloads = {}
    for player, spec in assignment["agents_by_player"].items():
        role = "x" if team_of(player) == side_x else "y"
        agent_payloads[player.name] = agent_timings[player].payload(spec, role)
    return {
        "task_id": task.task_id,
        "suite": task.suite_name,
        "cell_id": task.cell.cell_id,
        "cell_label": task.cell.label,
        "game_index": task.game_index,
        "seed": task.game_seed,
        "max_turns": task.cell.max_turns,
        "turns": turns,
        "capped": capped,
        "winner_side": winner_side,
        "team_x_side": side_x.value,
        "team_y_side": side_y.value,
        "team_x_order_reversed": assignment["x_reversed"],
        "team_y_order_reversed": assignment["y_reversed"],
        "x_won": x_won,
        "team_x_label": task.cell.team_x.label,
        "team_y_label": task.cell.team_y.label,
        "team_x": side_payloads[side_x.value],
        "team_y": side_payloads[side_y.value],
        "side_a": side_payloads[Team.A.value],
        "side_b": side_payloads[Team.B.value],
        "agents": agent_payloads,
        "tags": dict(task.cell.tags),
    }


def _assignment(task: GameTask) -> dict[str, Any]:
    rotation = task.game_index % 4
    x_on_a = rotation in (0, 2)
    reverse_orders = rotation in (2, 3)
    x_team = task.cell.team_x.reversed() if reverse_orders else task.cell.team_x
    y_team = task.cell.team_y.reversed() if reverse_orders else task.cell.team_y
    if x_on_a:
        team_a, team_b = x_team, y_team
        side_x = Team.A
    else:
        team_a, team_b = y_team, x_team
        side_x = Team.B
    return {
        "side_x": side_x,
        "x_reversed": reverse_orders,
        "y_reversed": reverse_orders,
        "agents_by_player": {
            PlayerId.A1: team_a.first,
            PlayerId.A2: team_a.second,
            PlayerId.B1: team_b.first,
            PlayerId.B2: team_b.second,
        },
    }


def _build_agents(task: GameTask, assignment: dict[str, Any]) -> dict[PlayerId, object]:
    if task.suite_name.startswith("ppo-ablation") and task.cell.cell_id in {
        "ranking_vs_heuristic",
        "ppo_vs_heuristic",
    }:
        return _build_ppo_paired_agents(task, assignment)
    return {
        player: build_agent(spec, _agent_seed(task.game_seed, player))
        for player, spec in assignment["agents_by_player"].items()
    }


def _build_ppo_paired_agents(task: GameTask, assignment: dict[str, Any]) -> dict[PlayerId, object]:
    side_x = assignment["side_x"]
    x_players = [player for player in assignment["agents_by_player"] if team_of(player) == side_x]
    y_players = [player for player in assignment["agents_by_player"] if team_of(player) != side_x]
    x_specs = [assignment["agents_by_player"][player] for player in x_players]
    policy_kinds = {spec.kind for spec in x_specs}
    if len(policy_kinds) != 1 or not policy_kinds <= {"ranking", "ppo"}:
        raise ValueError("The PPO ablation pairing requires a homogeneous ranking or PPO team")

    # Both ablation cells use the same shared-policy and per-game RNG schedule.
    shared = build_agent(x_specs[0], task.root_seed)
    for offset, target in enumerate(
        (shared, getattr(shared, "fallback_agent", None), getattr(shared, "candidate_agent", None))
    ):
        if target is not None and hasattr(target, "rng"):
            target.rng = random.Random(task.game_seed + 222 + offset)

    agents = {player: shared for player in x_players}
    for player in y_players:
        spec = assignment["agents_by_player"][player]
        agents[player] = build_agent(spec, task.game_seed + 101 + int(player) * 31)
    return agents


def _agent_seed(game_seed: int, player: PlayerId) -> int:
    return game_seed * 1_009 + int(player) * 97 + 17


def _board_counts(state, team: Team) -> tuple[int, int, int]:
    safe = 0
    track = 0
    ready = 0
    for player in TEAM_PLAYERS[team]:
        for pawn in player_pawns(player):
            position = get_pawn_position(state, pawn)
            safe += int(position.kind == PositionKind.SAFE)
            track += int(position.kind == PositionKind.TRACK)
            ready += int(position.kind == PositionKind.TRACK and pawn_safe_entry_ready(state, pawn))
    return safe, track, ready


def _transition_metrics(before, after, acting_team: Team) -> dict[str, int]:
    captures = 0
    friendly_returns = 0
    safe_entries = 0
    base_entries = 0
    for index, (before_position, after_position) in enumerate(zip(before.pawn_positions, after.pawn_positions)):
        pawn = index_to_pawn(index)
        owner_team = team_of(pawn.owner)
        returned = before_position.kind != PositionKind.BASE and after_position.kind == PositionKind.BASE
        if returned and owner_team != acting_team:
            captures += 1
        elif returned and owner_team == acting_team:
            friendly_returns += 1
        if owner_team == acting_team:
            safe_entries += int(
                before_position.kind != PositionKind.SAFE and after_position.kind == PositionKind.SAFE
            )
            base_entries += int(
                before_position.kind == PositionKind.BASE and after_position.kind == PositionKind.TRACK
            )
    return {
        "captures": captures,
        "friendly_returns": friendly_returns,
        "safe_entries": safe_entries,
        "base_entries": base_entries,
    }
