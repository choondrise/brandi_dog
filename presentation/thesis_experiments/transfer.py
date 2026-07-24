from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .models import ExperimentSuite
from .runner import suite_tasks
from .storage import (
    append_error,
    append_result,
    initialize_suite,
    read_jsonl,
    suite_directory,
)


def merge_suite_results(
    suite: ExperimentSuite,
    source_root: Path,
    output_root: Path,
) -> dict[str, int]:
    source_directory = suite_directory(source_root, suite.name)
    source_manifest_path = source_directory / "manifest.json"
    if not source_manifest_path.is_file():
        raise FileNotFoundError(f"Missing source manifest: {source_manifest_path}")

    target_directory = initialize_suite(output_root, suite)
    target_manifest_path = target_directory / "manifest.json"
    source_manifest = _read_json(source_manifest_path)
    target_manifest = _read_json(target_manifest_path)
    if source_manifest.get("manifest_sha256") != target_manifest.get("manifest_sha256"):
        raise RuntimeError(
            f"Manifest mismatch for {suite.name}. The source and destination were not "
            "produced from the same suite, code, and model artifacts."
        )

    expected_task_ids = {task.task_id for task in suite_tasks(suite)}
    source_results = _index_results(
        read_jsonl(source_directory / "games.jsonl"),
        expected_task_ids,
        label="source",
    )
    target_results = _index_results(
        read_jsonl(target_directory / "games.jsonl"),
        expected_task_ids,
        label="destination",
    )

    conflicts = [
        task_id
        for task_id in source_results.keys() & target_results.keys()
        if _canonical(source_results[task_id]) != _canonical(target_results[task_id])
    ]
    if conflicts:
        preview = ", ".join(sorted(conflicts)[:5])
        raise RuntimeError(
            f"Conflicting duplicate results for {suite.name}: {preview}. "
            "Do not overlap shards or combine results from different runtime environments."
        )

    new_results = [
        row
        for task_id, row in source_results.items()
        if task_id not in target_results
    ]
    for row in new_results:
        append_result(target_directory, row)

    source_errors = read_jsonl(source_directory / "errors.jsonl")
    existing_errors = {
        _canonical(row) for row in read_jsonl(target_directory / "errors.jsonl")
    }
    new_errors = []
    for row in source_errors:
        canonical = _canonical(row)
        if canonical in existing_errors:
            continue
        existing_errors.add(canonical)
        new_errors.append(row)
    for row in new_errors:
        append_error(target_directory, row)

    return {
        "source_results": len(source_results),
        "added_results": len(new_results),
        "duplicate_results": len(source_results) - len(new_results),
        "added_errors": len(new_errors),
        "destination_results": len(target_results) + len(new_results),
    }


def _index_results(
    rows: list[dict[str, Any]],
    expected_task_ids: set[str],
    *,
    label: str,
) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for row in rows:
        task_id = str(row.get("task_id", ""))
        if task_id not in expected_task_ids:
            raise ValueError(f"Unexpected {label} task_id: {task_id!r}")
        existing = indexed.get(task_id)
        if existing is not None and _canonical(existing) != _canonical(row):
            raise ValueError(f"Conflicting duplicate inside {label}: {task_id}")
        indexed[task_id] = row
    return indexed


def _read_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as source:
        return json.load(source)


def _canonical(payload: dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))
