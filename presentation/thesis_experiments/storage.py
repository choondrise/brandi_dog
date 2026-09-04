from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from .models import ExperimentSuite


PRESENTATION_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PRESENTATION_ROOT.parent
DEFAULT_OUTPUT_ROOT = PRESENTATION_ROOT / "data" / "experiments"
MANIFEST_SCHEMA_VERSION = 1


def suite_directory(output_root: Path, suite_name: str) -> Path:
    return output_root / suite_name


def initialize_suite(output_root: Path, suite: ExperimentSuite) -> Path:
    directory = suite_directory(output_root, suite.name)
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "manifest.json"
    payload = manifest_payload(suite)
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        if existing.get("manifest_sha256") != payload["manifest_sha256"]:
            raise RuntimeError(
                f"Existing manifest differs for {suite.name}: {manifest_path}. "
                "Use a different output root instead of mixing configurations."
            )
    else:
        atomic_json_write(manifest_path, payload)
    return directory


def manifest_payload(suite: ExperimentSuite) -> dict[str, Any]:
    payload = suite.to_dict()
    payload["schema_version"] = MANIFEST_SCHEMA_VERSION
    payload["provenance"] = experiment_provenance()
    payload["manifest_sha256"] = manifest_hash(payload)
    return payload


def manifest_hash(payload: dict[str, Any]) -> str:
    canonical = dict(payload)
    canonical.pop("manifest_sha256", None)
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def experiment_provenance() -> dict[str, Any]:
    from .agents import required_artifacts

    experiment_files = sorted((PRESENTATION_ROOT / "thesis_experiments").glob("*.py"))
    implementation_files = [
        *sorted((REPOSITORY_ROOT / "brandi_dog" / "engine").rglob("*.py")),
        REPOSITORY_ROOT / "brandi_dog" / "agents" / "advanced_heuristic_agent.py",
        REPOSITORY_ROOT / "brandi_dog" / "agents" / "deep_learning_agent.py",
        REPOSITORY_ROOT / "brandi_dog" / "agents" / "monte_carlo_imperfect.py",
        *sorted((REPOSITORY_ROOT / "brandi_dog" / "agents" / "supervised_learning").glob("*.py")),
    ]
    artifacts = {
        artifact_name: _file_sha256(path)
        for artifact_name, path in required_artifacts().items()
        if path.is_file()
    }
    return {
        "experiment_code_sha256": _files_sha256(experiment_files),
        "engine_and_agent_code_sha256": _files_sha256(implementation_files),
        "model_artifacts_sha256": artifacts,
    }


def completed_task_ids(directory: Path) -> set[str]:
    return {str(row["task_id"]) for row in read_jsonl(directory / "games.jsonl") if "task_id" in row}


def append_result(directory: Path, result: dict[str, Any]) -> None:
    append_jsonl(directory / "games.jsonl", result)


def append_error(directory: Path, error: dict[str, Any]) -> None:
    append_jsonl(directory / "errors.jsonl", error)


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as output:
        output.write(json.dumps(payload, sort_keys=True, separators=(",", ":")))
        output.write("\n")
        output.flush()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}") from exc
    return rows


def atomic_json_write(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _files_sha256(paths: Iterable[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        if not path.is_file():
            continue
        digest.update(str(path.relative_to(REPOSITORY_ROOT)).encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(_file_sha256(path)))
    return digest.hexdigest()
