from __future__ import annotations

import random
from dataclasses import replace
from typing import Iterable

from brandi_dog.engine.state import GameState, PlayerId

KnownCard = tuple[PlayerId, int]


def determinize_hidden_hands_with_known_cards(
    state: GameState,
    observer: PlayerId,
    rng: random.Random,
    known_cards: Iterable[KnownCard] = (),
) -> GameState:
    """Sample hidden hands while forcing still-plausible known cards.

    Known cards are represented as ``(owner, card_id)`` pairs. A known card is
    only forced if it is still in that hidden owner's actual hand at this state.
    If it was played, discarded, or otherwise moved, it is ignored.
    """

    hands = [tuple(hand) for hand in state.hands]
    hidden_players = [player for player in PlayerId if player != observer]
    hidden_player_set = set(hidden_players)
    hidden_pool: list[int] = []
    for player in hidden_players:
        hidden_pool.extend(hands[int(player)])
    hidden_pool.extend(state.draw_pile)

    forced_by_player: dict[PlayerId, list[int]] = {player: [] for player in hidden_players}
    hidden_pool_set = set(hidden_pool)
    for owner, card_id in known_cards:
        if owner not in hidden_player_set:
            continue
        if card_id not in hands[int(owner)]:
            continue
        if card_id not in hidden_pool_set:
            continue
        if card_id in forced_by_player[owner]:
            continue
        forced_by_player[owner].append(card_id)

    remaining_pool = list(hidden_pool)
    for forced_cards in forced_by_player.values():
        for card_id in forced_cards:
            try:
                remaining_pool.remove(card_id)
            except ValueError:
                pass
    rng.shuffle(remaining_pool)

    cursor = 0
    for player in hidden_players:
        target_count = len(hands[int(player)])
        forced = forced_by_player[player][:target_count]
        fill_count = target_count - len(forced)
        hands[int(player)] = tuple(forced + remaining_pool[cursor : cursor + fill_count])
        cursor += fill_count

    return replace(state, hands=tuple(hands), draw_pile=tuple(remaining_pool[cursor:]))
