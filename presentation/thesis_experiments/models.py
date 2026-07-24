from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Optional, Tuple


@dataclass(frozen=True)
class AgentSpec:
    kind: str
    label: str
    options: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TeamSpec:
    first: AgentSpec
    second: AgentSpec
    label: str

    @property
    def homogeneous(self) -> bool:
        return self.first == self.second

    def reversed(self) -> "TeamSpec":
        return TeamSpec(first=self.second, second=self.first, label=self.label)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ExperimentCell:
    cell_id: str
    label: str
    team_x: TeamSpec
    team_y: TeamSpec
    games: int
    seed_offset: int
    max_turns: int = 1_000
    capture_latencies: bool = False
    tags: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ExperimentSuite:
    name: str
    description: str
    root_seed: int
    cells: Tuple[ExperimentCell, ...]

    @property
    def total_games(self) -> int:
        return sum(cell.games for cell in self.cells)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class GameTask:
    suite_name: str
    root_seed: int
    cell: ExperimentCell
    game_index: int

    @property
    def task_id(self) -> str:
        return f"{self.cell.cell_id}:{self.game_index:06d}"

    @property
    def game_seed(self) -> int:
        return self.root_seed + self.cell.seed_offset + self.game_index


@dataclass
class TeamCounters:
    captures: int = 0
    friendly_returns: int = 0
    discards: int = 0
    skips: int = 0
    cards_played: int = 0
    safe_entries: int = 0
    base_entries: int = 0
    play_decisions: int = 0
    swap_decisions: int = 0
    decision_seconds: float = 0.0
    max_decision_seconds: float = 0.0
    occupancy_samples: int = 0
    safe_pawn_sum: int = 0
    track_pawn_sum: int = 0
    ready_pawn_sum: int = 0
    decision_latencies_ms: list[float] = field(default_factory=list)

    def observe_board(self, safe: int, track: int, ready: int) -> None:
        self.occupancy_samples += 1
        self.safe_pawn_sum += safe
        self.track_pawn_sum += track
        self.ready_pawn_sum += ready

    def record_latency(self, seconds: float, capture_samples: bool) -> None:
        self.decision_seconds += seconds
        self.max_decision_seconds = max(self.max_decision_seconds, seconds)
        if capture_samples:
            self.decision_latencies_ms.append(seconds * 1_000.0)

    def payload(self, final_safe: int, final_track: int, final_ready: int) -> dict[str, Any]:
        observations = max(1, self.occupancy_samples)
        decisions = max(1, self.play_decisions + self.swap_decisions)
        return {
            "captures": self.captures,
            "friendly_returns": self.friendly_returns,
            "discards": self.discards,
            "skips": self.skips,
            "cards_played": self.cards_played,
            "safe_entries": self.safe_entries,
            "base_entries": self.base_entries,
            "play_decisions": self.play_decisions,
            "swap_decisions": self.swap_decisions,
            "decision_seconds": self.decision_seconds,
            "mean_decision_ms": 1_000.0 * self.decision_seconds / decisions,
            "max_decision_ms": 1_000.0 * self.max_decision_seconds,
            "average_safe_pawns": self.safe_pawn_sum / observations,
            "average_track_pawns": self.track_pawn_sum / observations,
            "average_ready_pawns": self.ready_pawn_sum / observations,
            "final_safe_pawns": final_safe,
            "final_track_pawns": final_track,
            "final_ready_pawns": final_ready,
            "decision_latencies_ms": self.decision_latencies_ms,
        }


@dataclass
class AgentTiming:
    play_decisions: int = 0
    swap_decisions: int = 0
    play_seconds: float = 0.0
    swap_seconds: float = 0.0
    max_play_seconds: float = 0.0
    play_latencies_ms: list[float] = field(default_factory=list)

    def record(self, seconds: float, *, is_play: bool, capture_samples: bool) -> None:
        if is_play:
            self.play_decisions += 1
            self.play_seconds += seconds
            self.max_play_seconds = max(self.max_play_seconds, seconds)
            if capture_samples:
                self.play_latencies_ms.append(seconds * 1_000.0)
        else:
            self.swap_decisions += 1
            self.swap_seconds += seconds

    def payload(self, spec: AgentSpec, team_role: str) -> dict[str, Any]:
        return {
            "kind": spec.kind,
            "label": spec.label,
            "options": dict(spec.options),
            "team_role": team_role,
            "play_decisions": self.play_decisions,
            "swap_decisions": self.swap_decisions,
            "play_seconds": self.play_seconds,
            "swap_seconds": self.swap_seconds,
            "mean_play_decision_ms": 1_000.0 * self.play_seconds / max(1, self.play_decisions),
            "max_play_decision_ms": 1_000.0 * self.max_play_seconds,
            "play_latencies_ms": self.play_latencies_ms,
        }


def agent_option(spec: AgentSpec, name: str, default: Any = None) -> Any:
    return spec.options.get(name, default)
