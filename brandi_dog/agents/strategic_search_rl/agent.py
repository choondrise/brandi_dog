from __future__ import annotations

from typing import Iterable

from brandi_dog.agents.deep_learning_agent import DeepLearningAgent
from brandi_dog.agents.supervised_learning.model import torch
from brandi_dog.engine.actions import Action
from brandi_dog.engine.engine import GameEngine
from brandi_dog.engine.state import GameState, RoundStage, team_of

from .candidates import admit_policy_actions


class StrategicSearchRLAgent(DeepLearningAgent):
    """Fast deployed policy distilled from strategic belief search.

    Unlike the historical ranking agent, this policy admits the engine's full
    legal action set. It conditionally suppresses allied captures, but otherwise
    performs one batched neural scoring pass and never runs Monte Carlo live.
    """

    def _candidate_actions(self, engine: GameEngine, state: GameState) -> tuple[Action, ...]:
        legal = engine.legal_actions(state)
        if state.round_stage != RoundStage.PLAY_LOOP or not legal:
            return legal
        return admit_policy_actions(engine, state, legal, team_of(state.play_current))

    def score_actions(
        self,
        engine: GameEngine,
        state: GameState,
        actions: Iterable[Action],
    ) -> list[float]:
        if torch is None:
            raise ImportError("PyTorch is required to score strategic policy actions")
        action_tuple = tuple(actions)
        if not action_tuple:
            return []
        features = self._encode_live_actions(engine, state, action_tuple)
        action_tensor = torch.tensor(features, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            scores = self.model(self._empty_state, action_tensor)
        return [float(value) for value in scores.detach().cpu().tolist()]

    def encode_actions(
        self,
        engine: GameEngine,
        state: GameState,
        actions: Iterable[Action],
    ) -> list[list[float]]:
        action_tuple = tuple(actions)
        if not action_tuple:
            return []
        return self._encode_live_actions(engine, state, action_tuple)
