from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator

from brandi_dog.agents import AdvancedHeuristicAgent
from brandi_dog.agents.deep_learning_agent import DeepLearningAgent
from brandi_dog.agents.supervised_learning.model import torch
from brandi_dog.engine.actions import (
    Action,
    PlayEnterAction,
    PlayJackSwapAction,
    PlaySevenSplitAction,
    SwapCardAction,
)
from brandi_dog.engine.engine import GameEngine
from brandi_dog.engine.state import (
    GameState,
    PlayerId,
    PositionKind,
    RoundStage,
    active_swap_player,
    get_pawn_position,
    player_pawns,
    team_of,
    teammate_of,
)

from .config import TeacherDatasetConfig
from .scenarios import build_target_scenario
from .search import SearchResult, StrategicBeliefSearch, _reset_agent_rng


SCHEMA_VERSION = 1


@dataclass(frozen=True)
class TeacherSample:
    candidate_features: Any
    target_probabilities: Any
    search_scores: Any
    metadata: dict[str, Any]


class TeacherShardWriter:
    def __init__(self, config: TeacherDatasetConfig) -> None:
        if torch is None:
            raise ImportError("PyTorch is required for teacher dataset shards")
        self.config = config
        self.output_dir = Path(config.output_dir)
        self.shard_dir = self.output_dir / "shards"
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.shard_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.output_dir / "manifest.json"
        self.buffer: list[dict[str, Any]] = []
        self.manifest = self._load_or_create_manifest()

    @property
    def sample_count(self) -> int:
        return int(self.manifest["sample_count"]) + len(self.buffer)

    @property
    def committed_count(self) -> int:
        return int(self.manifest["sample_count"])

    def append(self, sample: TeacherSample) -> None:
        self.buffer.append(
            {
                "candidate_features": torch.as_tensor(sample.candidate_features, dtype=torch.float16),
                "target_probabilities": torch.as_tensor(sample.target_probabilities, dtype=torch.float32),
                "search_scores": torch.as_tensor(sample.search_scores, dtype=torch.float32),
                "metadata": sample.metadata,
            }
        )
        if len(self.buffer) >= self.config.shard_size:
            self.flush()

    def flush(self) -> None:
        if not self.buffer:
            return
        shard_index = len(self.manifest["shards"])
        filename = f"teacher_{shard_index:06d}.pt"
        final_path = self.shard_dir / filename
        temporary_path = self.shard_dir / f".{filename}.tmp"
        torch.save(
            {
                "schema_version": SCHEMA_VERSION,
                "samples": self.buffer,
            },
            temporary_path,
        )
        temporary_path.replace(final_path)
        self.manifest["shards"].append(
            {
                "path": f"shards/{filename}",
                "samples": len(self.buffer),
            }
        )
        self.manifest["sample_count"] += len(self.buffer)
        self.buffer = []
        self._write_manifest()

    def _load_or_create_manifest(self) -> dict[str, Any]:
        if self.manifest_path.is_file():
            payload = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if payload.get("schema_version") != SCHEMA_VERSION:
                raise ValueError("Teacher dataset schema version does not match this code")
            return payload
        payload = {
            "schema_version": SCHEMA_VERSION,
            "sample_count": 0,
            "shards": [],
            "source": "strategic_search_rl",
            "config": self.config.to_dict(),
            "created_unix": time.time(),
        }
        self.manifest = payload
        self._write_manifest()
        return payload

    def _write_manifest(self) -> None:
        temporary_path = self.manifest_path.with_suffix(".json.tmp")
        temporary_path.write_text(
            json.dumps(self.manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        temporary_path.replace(self.manifest_path)


class TeacherDatasetBuilder:
    def __init__(self, config: TeacherDatasetConfig) -> None:
        if torch is None:
            raise ImportError("PyTorch is required for strategic teacher generation")
        config.validate()
        self.config = config
        self.rng = random.Random(config.seed)
        self.writer = TeacherShardWriter(config)
        self.search = StrategicBeliefSearch(
            initial_model_path=config.initial_model_path,
            config=config.search,
            seed=config.seed,
            device=config.device,
            snapshot_paths=config.snapshot_paths,
        )
        self.model_agents: dict[tuple[str, int], DeepLearningAgent] = {}

    def build(self) -> dict[str, Any]:
        natural_goal = int(round(self.config.target_states * self.config.natural_fraction))
        targeted_goal = self.config.target_states - natural_goal
        natural_count, targeted_count, scenario_count = self._existing_source_counts()
        started = time.monotonic()
        games = 0

        scenario_goal = targeted_goal // 2
        scenario_attempt = scenario_count
        while (
            scenario_count < scenario_goal
            and targeted_count < targeted_goal
            and self.writer.sample_count < self.config.target_states
        ):
            engine = GameEngine(seed=self.config.seed + 50_000_003 + scenario_attempt)
            scenario = build_target_scenario(engine, self.config.seed, scenario_attempt)
            legal = engine.legal_actions(scenario.state)
            scenario_attempt += 1
            if len(legal) < 2:
                continue
            result = self.search.search(engine, scenario.state)
            if len(result.candidates) < 2:
                continue
            self.writer.append(
                self._encode_sample(
                    engine,
                    scenario.state,
                    scenario.state.play_current,
                    "targeted_scenario",
                    frozenset({scenario.name}),
                    -scenario_attempt,
                    0,
                    result,
                )
            )
            scenario_count += 1
            targeted_count += 1
            self._print_progress(natural_count, targeted_count, -1, started)

        while self.writer.sample_count < self.config.target_states and games < self.config.max_games:
            game_index = games + 1
            engine = GameEngine(seed=self.config.seed + game_index * 9_973)
            state = engine.reset()
            agents = self._game_agents(game_index)
            known_cards: dict[PlayerId, dict[int, PlayerId]] = {player: {} for player in PlayerId}
            current_round = state.deal_round_index
            turns = 0

            while state.round_stage != RoundStage.GAME_OVER and turns < self.config.max_turns_per_game:
                if state.deal_round_index != current_round:
                    current_round = state.deal_round_index
                    known_cards = {player: {} for player in PlayerId}

                actor = active_swap_player(state) if state.round_stage == RoundStage.TEAM_SWAPS else state.play_current
                if state.round_stage == RoundStage.PLAY_LOOP:
                    legal = engine.legal_actions(state)
                    categories = classify_strategic_state(engine, state, legal)
                    source: str | None = None
                    if categories and targeted_count < targeted_goal:
                        source = "targeted_mined"
                    elif natural_count < natural_goal and self._accept_natural_state(game_index, turns):
                        source = "natural"
                    if source is not None and len(legal) > 1:
                        known = _known_cards_for_observer(state, actor, known_cards[actor])
                        result = self.search.search(engine, state, known_cards=known)
                        if len(result.candidates) > 1:
                            sample = self._encode_sample(
                                engine,
                                state,
                                actor,
                                source,
                                categories,
                                game_index,
                                turns,
                                result,
                            )
                            self.writer.append(sample)
                            if source.startswith("targeted"):
                                targeted_count += 1
                            else:
                                natural_count += 1
                            self._print_progress(natural_count, targeted_count, games, started)
                            if self.writer.sample_count >= self.config.target_states:
                                break

                action = agents[actor].select_action(engine, state)
                if isinstance(action, SwapCardAction):
                    known_cards[actor][action.card_id] = teammate_of(actor)
                state = engine.step(state, action)
                turns += 1
            games += 1

        self.writer.flush()
        if self.writer.sample_count < self.config.target_states:
            raise RuntimeError(
                f"Stopped after {games} games with {self.writer.sample_count}/{self.config.target_states} samples"
            )
        summary = {
            "samples": self.writer.sample_count,
            "natural_samples": natural_count,
            "targeted_samples": targeted_count,
            "targeted_scenario_samples": scenario_count,
            "games": games,
            "elapsed_seconds": time.monotonic() - started,
            "manifest": str(self.writer.manifest_path),
        }
        (Path(self.config.output_dir) / "generation_summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        return summary

    def _encode_sample(
        self,
        engine: GameEngine,
        state: GameState,
        actor: PlayerId,
        source: str,
        categories: frozenset[str],
        game_index: int,
        turn_index: int,
        result: SearchResult,
    ) -> TeacherSample:
        actions = tuple(candidate.action for candidate in result.candidates)
        features = self.search.cheap_policy.encode_actions(engine, state, actions)
        search_scores = [candidate.mean for candidate in result.candidates]
        model_scores = [candidate.model_score for candidate in result.candidates]
        model_choice = max(range(len(model_scores)), key=model_scores.__getitem__)
        teacher_entropy = -sum(
            probability * math.log(max(probability, 1e-12))
            for probability in result.probabilities
        )
        return TeacherSample(
            candidate_features=features,
            target_probabilities=result.probabilities,
            search_scores=search_scores,
            metadata={
                "source": source,
                "categories": sorted(categories),
                "game_index": game_index,
                "turn_index": turn_index,
                "player": int(actor),
                "team": team_of(actor).value,
                "legal_actions": result.legal_action_count,
                "admitted_actions": result.admitted_action_count,
                "frontier_actions": len(result.candidates),
                "allied_capture_suppressed": result.allied_capture_suppressed,
                "equivalent_results_removed": result.equivalent_results_removed,
                "beam_width": result.beam_width,
                "expanded_determinizations": result.expanded_determinizations,
                "search_standard_errors": [candidate.standard_error for candidate in result.candidates],
                "immediate_scores": [candidate.immediate_score for candidate in result.candidates],
                "model_scores": model_scores,
                "teacher_entropy": teacher_entropy,
                "teacher_best_index": result.best_index,
                "initial_model_choice_index": model_choice,
                "initial_model_search_regret": max(search_scores) - search_scores[model_choice],
                "action_types": [type(action).__name__ for action in actions],
                "represented_ranks": [
                    getattr(getattr(action, "represented_rank", None), "value", None)
                    for action in actions
                ],
            },
        )

    def _game_agents(self, game_index: int) -> dict[PlayerId, object]:
        agents: dict[PlayerId, object] = {}
        for player in PlayerId:
            seed = self.config.seed + game_index * 65_537 + int(player) * 997
            draw = random.Random(seed).random()
            mix = self.config.search.rollout_mix
            if draw < mix.advanced:
                agents[player] = AdvancedHeuristicAgent(seed=seed, style="balanced")
                continue
            if draw < mix.advanced + mix.ranking or not self.config.snapshot_paths:
                path = self.config.initial_model_path
            else:
                path = self.config.snapshot_paths[
                    random.Random(seed + 1).randrange(len(self.config.snapshot_paths))
                ]
            cache_key = (path, int(player))
            agent = self.model_agents.get(cache_key)
            if agent is None:
                agent = DeepLearningAgent(
                    seed=seed,
                    weights_path=path,
                    device="cpu",
                    encoder="v2",
                )
                self.model_agents[cache_key] = agent
            _reset_agent_rng(agent, seed)
            agents[player] = agent
        return agents

    def _existing_source_counts(self) -> tuple[int, int, int]:
        natural = 0
        targeted = 0
        scenarios = 0
        for sample in iter_teacher_samples(self.config.output_dir):
            source = sample["metadata"].get("source")
            natural += int(source == "natural")
            targeted += int(isinstance(source, str) and source.startswith("targeted"))
            scenarios += int(source == "targeted_scenario")
        return natural, targeted, scenarios

    def _accept_natural_state(self, game_index: int, turn_index: int) -> bool:
        return random.Random(self.config.seed + game_index * 104_729 + turn_index * 193).random() < 0.25

    def _print_progress(self, natural: int, targeted: int, games: int, started: float) -> None:
        count = natural + targeted
        if count == 1 or count % 25 == 0 or count == self.config.target_states:
            print(
                f"Teacher states={count}/{self.config.target_states} natural={natural} "
                f"targeted={targeted} games={games + 1} elapsed={time.monotonic() - started:.1f}s",
                flush=True,
            )


def iter_teacher_samples(dataset_dir: str | Path) -> Iterator[dict[str, Any]]:
    if torch is None:
        raise ImportError("PyTorch is required to read teacher shards")
    root = Path(dataset_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported teacher dataset schema")
    for shard in manifest.get("shards", []):
        payload = torch.load(root / shard["path"], map_location="cpu", weights_only=False)
        if payload.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"Unsupported shard schema: {shard['path']}")
        yield from payload["samples"]


def classify_strategic_state(
    engine: GameEngine,
    state: GameState,
    legal: Iterable[Action] | None = None,
) -> frozenset[str]:
    actions = tuple(legal) if legal is not None else engine.legal_actions(state)
    categories: set[str] = set()
    if any(isinstance(action, PlaySevenSplitAction) for action in actions):
        categories.add("seven")
    if any(isinstance(action, PlayEnterAction) for action in actions):
        categories.add("entry")
    if any(isinstance(action, PlayJackSwapAction) for action in actions):
        categories.add("jack")
    if any(
        get_pawn_position(state, pawn).kind == PositionKind.TRACK
        and get_pawn_position(state, pawn).index is not None
        for player in PlayerId
        for pawn in player_pawns(player)
    ) and _has_entry_block(state):
        categories.add("blocking")
    return frozenset(categories)


def _has_entry_block(state: GameState) -> bool:
    from brandi_dog.engine.board import entry_index

    return any(
        (position := get_pawn_position(state, pawn)).kind == PositionKind.TRACK
        and position.index == entry_index(pawn.owner)
        for player in PlayerId
        for pawn in player_pawns(player)
    )


def _known_cards_for_observer(
    state: GameState,
    observer: PlayerId,
    remembered: dict[int, PlayerId],
) -> tuple[tuple[PlayerId, int], ...]:
    known: list[tuple[PlayerId, int]] = []
    for card_id, owner in list(remembered.items()):
        if card_id in state.hands[int(owner)]:
            known.append((owner, card_id))
        else:
            remembered.pop(card_id, None)
    return tuple(known)
