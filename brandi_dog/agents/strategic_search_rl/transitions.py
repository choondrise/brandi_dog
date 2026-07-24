from __future__ import annotations

from typing import Optional

from brandi_dog.engine import rules as engine_rules
from brandi_dog.engine.actions import (
    Action,
    DiscardHandAction,
    PlayEnterAction,
    PlayJackSwapAction,
    PlaySevenSplitAction,
    PlayStepCardAction,
    SkipTurnAction,
    SwapCardAction,
)
from brandi_dog.engine.cards import Card
from brandi_dog.engine.state import GameState


def apply_known_legal_action(
    state: GameState,
    action: Action,
    cards_by_id: dict[int, Card],
) -> Optional[GameState]:
    """Apply an action already returned by the engine's legal-action generator.

    ``rules.apply_action`` validates by regenerating all legal actions. Search,
    encoding, and PPO already hold an engine-generated action, so repeating that
    generation for every candidate is quadratic on large 7 states. This uses
    the same type-specific transition functions as ``DeepLearningAgent`` and
    still treats transition errors as an invalid candidate.
    """

    try:
        if isinstance(action, SwapCardAction):
            return engine_rules._apply_swap_action(state, action)
        if isinstance(action, SkipTurnAction):
            return engine_rules.apply_action(state, action, cards_by_id)
        if isinstance(action, DiscardHandAction):
            return engine_rules._apply_discard_hand_action(state, action)
        if isinstance(action, PlayEnterAction):
            return engine_rules._apply_play_enter_action(state, action, cards_by_id)
        if isinstance(action, PlayStepCardAction):
            return engine_rules._apply_play_step_action(state, action, cards_by_id)
        if isinstance(action, PlayJackSwapAction):
            return engine_rules._apply_play_jack_action(state, action, cards_by_id)
        if isinstance(action, PlaySevenSplitAction):
            return engine_rules._apply_play_seven_action(state, action, cards_by_id)
        return None
    except (KeyError, ValueError):
        return None
