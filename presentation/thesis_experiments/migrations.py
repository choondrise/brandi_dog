from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .models import ExperimentSuite, GameTask
from .storage import (
    atomic_json_write,
    manifest_hash,
    manifest_payload,
    read_jsonl,
    suite_directory,
)
from .suites import build_suite, legacy_ppo_ablation_suite


PPO_ABLATION_BACKUP = "manifest.before-paired-ablation.json"
PPO_ABLATION_MIGRATION_REPORT = "paired_ablation_migration.json"


def prepare_paired_ppo_ablation(output_root: Path) -> dict[str, Any]:
    """Upgrade the legacy one-cell PPO ablation without discarding its games."""
    target_suite = build_suite("ppo-ablation")
    legacy_suite = legacy_ppo_ablation_suite()
    directory = suite_directory(output_root, target_suite.name)
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "manifest.json"
    games_path = directory / "games.jsonl"
    target_manifest = manifest_payload(target_suite)

    if not manifest_path.exists():
        if games_path.exists() and games_path.stat().st_size:
            raise RuntimeError(f"Cannot prepare {directory}: games.jsonl exists without a manifest")
        atomic_json_write(manifest_path, target_manifest)
        return {
            "status": "created",
            "preserved_results": 0,
            "target_games": target_suite.total_games,
            "pending_games": target_suite.total_games,
            "directory": str(directory),
        }

    existing = json.loads(manifest_path.read_text(encoding="utf-8"))
    if existing.get("manifest_sha256") == target_manifest["manifest_sha256"]:
        preserved = _validate_results(read_jsonl(games_path), target_suite)
        return {
            "status": "already_prepared",
            "preserved_results": preserved,
            "target_games": target_suite.total_games,
            "pending_games": target_suite.total_games - preserved,
            "directory": str(directory),
        }

    _validate_legacy_manifest(existing, legacy_suite, target_manifest)
    preserved = _validate_results(read_jsonl(games_path), legacy_suite)

    backup_path = directory / PPO_ABLATION_BACKUP
    if backup_path.exists():
        backup = json.loads(backup_path.read_text(encoding="utf-8"))
        if backup.get("manifest_sha256") != existing.get("manifest_sha256"):
            raise RuntimeError(f"Existing migration backup conflicts with {manifest_path}: {backup_path}")
    else:
        atomic_json_write(backup_path, existing)

    report = {
        "migration": "legacy_one_cell_to_paired_ppo_ablation",
        "migrated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_manifest_sha256": existing["manifest_sha256"],
        "target_manifest_sha256": target_manifest["manifest_sha256"],
        "source_experiment_code_sha256": existing["provenance"]["experiment_code_sha256"],
        "target_experiment_code_sha256": target_manifest["provenance"]["experiment_code_sha256"],
        "engine_and_agent_code_sha256": target_manifest["provenance"]["engine_and_agent_code_sha256"],
        "model_artifacts_sha256": target_manifest["provenance"]["model_artifacts_sha256"],
        "preserved_results": preserved,
        "target_games": target_suite.total_games,
        "pending_games": target_suite.total_games - preserved,
        "checks": [
            "source manifest hash",
            "legacy suite definition",
            "engine and agent code hash",
            "model artifact hashes",
            "task ids, seeds, sides, and seat rotations",
        ],
    }
    atomic_json_write(directory / PPO_ABLATION_MIGRATION_REPORT, report)
    # Activate the target manifest last so an interruption remains safely retryable.
    atomic_json_write(manifest_path, target_manifest)
    return {"status": "migrated", "directory": str(directory), **report}


def _validate_legacy_manifest(
    existing: dict[str, Any],
    legacy_suite: ExperimentSuite,
    target_manifest: dict[str, Any],
) -> None:
    if existing.get("manifest_sha256") != manifest_hash(existing):
        raise RuntimeError("Legacy PPO ablation manifest has an invalid hash")

    expected_definition = json.loads(json.dumps(legacy_suite.to_dict(), sort_keys=True))
    actual_definition = {key: existing.get(key) for key in expected_definition}
    if actual_definition != expected_definition:
        raise RuntimeError("Existing PPO ablation manifest is not the recognized legacy one-cell design")

    source_provenance = existing.get("provenance", {})
    target_provenance = target_manifest["provenance"]
    for key in ("engine_and_agent_code_sha256", "model_artifacts_sha256"):
        if source_provenance.get(key) != target_provenance.get(key):
            raise RuntimeError(f"Cannot pair results produced by different {key}")


def _validate_results(rows: list[dict[str, Any]], suite: ExperimentSuite) -> int:
    expected: dict[str, GameTask] = {}
    for cell in suite.cells:
        for game_index in range(cell.games):
            task = GameTask(suite.name, suite.root_seed, cell, game_index)
            expected[task.task_id] = task

    seen: set[str] = set()
    for row in rows:
        task_id = str(row.get("task_id", ""))
        if task_id in seen:
            raise RuntimeError(f"Duplicate PPO ablation result: {task_id}")
        if task_id not in expected:
            raise RuntimeError(f"Unknown PPO ablation result: {task_id}")
        seen.add(task_id)
        task = expected[task_id]
        rotation = task.game_index % 4
        expected_side = "A" if rotation in (0, 2) else "B"
        expected_reversed = rotation in (2, 3)
        checks = {
            "suite": task.suite_name,
            "cell_id": task.cell.cell_id,
            "game_index": task.game_index,
            "seed": task.game_seed,
            "team_x_side": expected_side,
            "team_x_order_reversed": expected_reversed,
            "team_y_order_reversed": expected_reversed,
        }
        for key, expected_value in checks.items():
            if row.get(key) != expected_value:
                raise RuntimeError(
                    f"Result {task_id} has {key}={row.get(key)!r}; expected {expected_value!r}"
                )
    return len(seen)
