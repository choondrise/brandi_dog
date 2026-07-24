from __future__ import annotations

from brandi_dog.agents.supervised_learning.encoders import PartialInfoPerspectiveEncoderV2, RANKS
from brandi_dog.agents.supervised_learning.serializers import serialize_card_map, serialize_state
from brandi_dog.engine.engine import GameEngine
from brandi_dog.engine.state import GameState, PlayerId


class CentralValueEncoder:
    """Training-only state encoder for the centralized value function.

    The deployed policy remains partial-information. The critic augments that
    observation with all hand, draw-pile, and discard-pile rank histograms to
    reduce variance during centralized training.
    """

    def __init__(self) -> None:
        self.policy_encoder = PartialInfoPerspectiveEncoderV2()

    def encode(
        self,
        engine: GameEngine,
        state: GameState,
        active_player: PlayerId,
    ) -> list[float]:
        state_payload = serialize_state(state)
        card_map = serialize_card_map(engine.cards_by_id)
        features = self.policy_encoder.encode_state(
            state_payload,
            active_player=int(active_player),
            cards_by_id=card_map,
        )
        roles = (
            active_player,
            PlayerId((int(active_player) + 2) % 4),
            PlayerId((int(active_player) + 1) % 4),
            PlayerId((int(active_player) + 3) % 4),
        )
        for player in roles:
            features.extend(self._rank_histogram(state.hands[int(player)], engine, scale=8.0))
        features.extend(self._rank_histogram(state.draw_pile, engine, scale=8.0))
        features.extend(self._rank_histogram(state.discard_pile, engine, scale=8.0))
        return features

    def feature_dim(self, engine: GameEngine, state: GameState) -> int:
        return len(self.encode(engine, state, PlayerId.A1))

    def _rank_histogram(self, card_ids, engine: GameEngine, scale: float) -> list[float]:
        counts = [0.0 for _ in RANKS]
        for card_id in card_ids:
            card = engine.cards_by_id.get(int(card_id))
            if card is not None and card.rank.value in RANKS:
                counts[RANKS.index(card.rank.value)] += 1.0
        return [count / scale for count in counts]
