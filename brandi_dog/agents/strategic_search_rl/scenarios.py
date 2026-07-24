from __future__ import annotations

import random
from dataclasses import dataclass

from brandi_dog.engine.board import MAIN_TRACK_LENGTH, entry_index
from brandi_dog.engine.cards import Rank
from brandi_dog.engine.engine import GameEngine
from brandi_dog.engine.state import (
    GameState,
    PawnRef,
    PlayerId,
    RoundStage,
    empty_swap_selections,
    initial_hands,
    initial_pawn_positions,
    initial_pawn_safe_entry_ready,
    safe_position,
    set_hand,
    set_pawn_position,
    set_pawn_safe_entry_ready,
    teammate_of,
    track_position,
)


@dataclass(frozen=True)
class TargetScenario:
    name: str
    state: GameState


def build_target_scenario(engine: GameEngine, seed: int, scenario_index: int) -> TargetScenario:
    rng = random.Random(seed + scenario_index * 65_537)
    actor = tuple(PlayerId)[scenario_index % len(PlayerId)]
    template = scenario_index % 5
    allocator = _CardAllocator(engine)
    if template == 0:
        return _ace_entry_vs_safe(engine, actor, allocator, rng)
    if template == 1:
        return _safe_entry_choice(engine, actor, allocator, rng)
    if template == 2:
        return _seven_capture(engine, actor, allocator, rng)
    if template == 3:
        return _entry_block(engine, actor, allocator, rng)
    return _pre_entry_position(engine, actor, allocator, rng)


def _ace_entry_vs_safe(
    engine: GameEngine,
    actor: PlayerId,
    allocator: "_CardAllocator",
    rng: random.Random,
) -> TargetScenario:
    state = _scenario_state(engine, actor)
    hand = (allocator.take(Rank.ACE), allocator.take(rng.choice((Rank.TWO, Rank.SIX, Rank.NINE))))
    state = set_hand(state, actor, hand)
    state = set_pawn_position(state, PawnRef(actor, 1), safe_position(rng.randrange(0, 2)))
    return _finish("ace_entry_vs_safe_depth", state, allocator, actor, rng)


def _safe_entry_choice(
    engine: GameEngine,
    actor: PlayerId,
    allocator: "_CardAllocator",
    rng: random.Random,
) -> TargetScenario:
    state = _scenario_state(engine, actor)
    pawn = PawnRef(actor, 0)
    state = set_pawn_position(state, pawn, track_position(entry_index(actor)))
    state = set_pawn_safe_entry_ready(state, pawn, True)
    state = set_pawn_position(
        state,
        PawnRef(teammate_of(actor), 0),
        track_position((entry_index(teammate_of(actor)) + 9) % MAIN_TRACK_LENGTH),
    )
    hand = (allocator.take(Rank.ACE), allocator.take(Rank.FOUR), allocator.take(Rank.SEVEN))
    state = set_hand(state, actor, hand)
    return _finish("safe_entry_or_continue", state, allocator, actor, rng)


def _seven_capture(
    engine: GameEngine,
    actor: PlayerId,
    allocator: "_CardAllocator",
    rng: random.Random,
) -> TargetScenario:
    state = _scenario_state(engine, actor)
    start = (entry_index(actor) + 7) % MAIN_TRACK_LENGTH
    state = set_pawn_position(state, PawnRef(actor, 0), track_position(start))
    state = set_pawn_position(
        state,
        PawnRef(teammate_of(actor), 0),
        track_position((start + 13) % MAIN_TRACK_LENGTH),
    )
    opponents = tuple(player for player in PlayerId if player not in (actor, teammate_of(actor)))
    state = set_pawn_position(state, PawnRef(opponents[0], 0), track_position((start + 3) % MAIN_TRACK_LENGTH))
    state = set_pawn_position(state, PawnRef(opponents[1], 0), track_position((start + 6) % MAIN_TRACK_LENGTH))
    hand = (allocator.take(Rank.SEVEN), allocator.take(Rank.FIVE))
    state = set_hand(state, actor, hand)
    return _finish("seven_capture_and_split", state, allocator, actor, rng)


def _entry_block(
    engine: GameEngine,
    actor: PlayerId,
    allocator: "_CardAllocator",
    rng: random.Random,
) -> TargetScenario:
    state = _scenario_state(engine, actor)
    state = set_pawn_position(state, PawnRef(actor, 0), track_position(entry_index(actor)))
    state = set_pawn_position(
        state,
        PawnRef(actor, 1),
        track_position((entry_index(actor) + 18) % MAIN_TRACK_LENGTH),
    )
    opponent = PlayerId((int(actor) + 1) % 4)
    state = set_pawn_position(
        state,
        PawnRef(opponent, 0),
        track_position((entry_index(actor) - 5) % MAIN_TRACK_LENGTH),
    )
    hand = (allocator.take(Rank.TWO), allocator.take(Rank.FOUR), allocator.take(Rank.JACK))
    state = set_hand(state, actor, hand)
    return _finish("entry_block_mobility", state, allocator, actor, rng)


def _pre_entry_position(
    engine: GameEngine,
    actor: PlayerId,
    allocator: "_CardAllocator",
    rng: random.Random,
) -> TargetScenario:
    state = _scenario_state(engine, actor)
    distance = rng.randrange(3, 8)
    pawn = PawnRef(actor, 0)
    state = set_pawn_position(
        state,
        pawn,
        track_position((entry_index(actor) - distance) % MAIN_TRACK_LENGTH),
    )
    state = set_pawn_safe_entry_ready(state, pawn, False)
    state = set_pawn_position(
        state,
        PawnRef(actor, 1),
        track_position((entry_index(actor) + 24) % MAIN_TRACK_LENGTH),
    )
    hand = (allocator.take(Rank.FOUR), allocator.take(Rank.SEVEN), allocator.take(Rank.ACE))
    state = set_hand(state, actor, hand)
    return _finish("bad_pre_entry_position", state, allocator, actor, rng)


def _scenario_state(engine: GameEngine, actor: PlayerId) -> GameState:
    return GameState(
        round_stage=RoundStage.PLAY_LOOP,
        deal_round_index=6,
        round_starter=actor,
        play_current=actor,
        swap_cursor=4,
        swap_selections=empty_swap_selections(),
        active_deal_size=4,
        hands=initial_hands(),
        pawn_positions=initial_pawn_positions(),
        pawn_safe_entry_ready=initial_pawn_safe_entry_ready(),
        draw_pile=(),
        discard_pile=(),
        winner=None,
    )


def _finish(
    name: str,
    state: GameState,
    allocator: "_CardAllocator",
    actor: PlayerId,
    rng: random.Random,
) -> TargetScenario:
    for player in PlayerId:
        if player == actor:
            continue
        state = set_hand(
            state,
            player,
            tuple(
                allocator.take_random(
                    rng,
                    allowed=(
                        Rank.TWO,
                        Rank.THREE,
                        Rank.FOUR,
                        Rank.FIVE,
                        Rank.SIX,
                        Rank.EIGHT,
                        Rank.NINE,
                        Rank.QUEEN,
                        Rank.KING,
                    ),
                )
                for _ in range(2)
            ),
        )
    used = {card_id for hand in state.hands for card_id in hand}
    draw_pile = tuple(card.card_id for card in allocator.engine.cards if card.card_id not in used)
    from dataclasses import replace

    return TargetScenario(name=name, state=replace(state, draw_pile=draw_pile))


class _CardAllocator:
    def __init__(self, engine: GameEngine) -> None:
        self.engine = engine
        self.available = list(engine.cards)

    def take(self, rank: Rank) -> int:
        for index, card in enumerate(self.available):
            if card.rank == rank:
                self.available.pop(index)
                return card.card_id
        raise ValueError(f"Scenario requested too many cards with rank {rank.value}")

    def take_random(self, rng: random.Random, allowed: tuple[Rank, ...]) -> int:
        candidates = [index for index, card in enumerate(self.available) if card.rank in allowed]
        if not candidates:
            raise ValueError("Scenario card pool is exhausted")
        card = self.available.pop(rng.choice(candidates))
        return card.card_id
