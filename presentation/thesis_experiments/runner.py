from __future__ import annotations

import multiprocessing as mp
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from .game import run_game_task
from .models import ExperimentSuite, GameTask
from .storage import append_error, append_result, completed_task_ids, initialize_suite


def suite_tasks(suite: ExperimentSuite) -> list[GameTask]:
    return [
        GameTask(suite_name=suite.name, root_seed=suite.root_seed, cell=cell, game_index=game_index)
        for cell in suite.cells
        for game_index in range(cell.games)
    ]


def tasks_for_shard(
    tasks: list[GameTask],
    shard_count: int,
    shard_index: int,
) -> list[GameTask]:
    if shard_count < 1:
        raise ValueError("--shard-count must be at least one")
    if not 0 <= shard_index < shard_count:
        raise ValueError("--shard-index must satisfy 0 <= index < shard-count")
    cell_indexes: dict[str, int] = {}
    selected = []
    for task in tasks:
        cell_index = cell_indexes.setdefault(task.cell.cell_id, len(cell_indexes))
        # Seat and side assignments repeat every four games. Keep each block
        # together so hardware is not confounded with one side of the board.
        block_index = task.game_index // 4
        if (cell_index + block_index) % shard_count == shard_index:
            selected.append(task)
    return selected


def run_suite(
    suite: ExperimentSuite,
    output_root: Path,
    workers: int,
    *,
    shard_count: int = 1,
    shard_index: int = 0,
) -> dict[str, int]:
    if workers < 1:
        raise ValueError("workers must be at least one")
    directory = initialize_suite(output_root, suite)
    completed = completed_task_ids(directory)
    all_tasks = suite_tasks(suite)
    tasks = tasks_for_shard(all_tasks, shard_count, shard_index)
    pending = [task for task in tasks if task.task_id not in completed]
    print(
        f"Suite {suite.name}: shard={shard_index + 1}/{shard_count} "
        f"selected={len(tasks)}/{len(all_tasks)} completed={len(tasks) - len(pending)} "
        f"pending={len(pending)} workers={workers}",
        flush=True,
    )
    if not pending:
        return {"total": len(tasks), "completed": len(tasks), "failed": 0}

    started = time.monotonic()
    failures = 0
    if workers == 1:
        for index, task in enumerate(pending, start=1):
            failures += _run_and_store(task, directory)
            _print_progress(index, len(pending), started)
    else:
        context = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=context) as executor:
            futures = {executor.submit(run_game_task, task): task for task in pending}
            for index, future in enumerate(as_completed(futures), start=1):
                task = futures[future]
                try:
                    append_result(directory, future.result())
                except Exception as exc:
                    failures += 1
                    append_error(
                        directory,
                        {
                            "task_id": task.task_id,
                            "error": repr(exc),
                            "traceback": traceback.format_exc(),
                        },
                    )
                    print(f"FAILED {task.task_id}: {exc}", flush=True)
                _print_progress(index, len(pending), started)

    selected_ids = {task.task_id for task in tasks}
    completed_now = len(completed_task_ids(directory) & selected_ids)
    print(f"Finished {suite.name}: completed={completed_now}/{len(tasks)} failed={failures}", flush=True)
    return {"total": len(tasks), "completed": completed_now, "failed": failures}


def _run_and_store(task: GameTask, directory: Path) -> int:
    try:
        append_result(directory, run_game_task(task))
        return 0
    except Exception as exc:
        append_error(
            directory,
            {"task_id": task.task_id, "error": repr(exc), "traceback": traceback.format_exc()},
        )
        print(f"FAILED {task.task_id}: {exc}", flush=True)
        return 1


def _print_progress(completed: int, total: int, started: float) -> None:
    interval = max(1, min(25, total // 100 or 1))
    if completed != total and completed % interval:
        return
    elapsed = time.monotonic() - started
    rate = completed / max(elapsed, 1e-9)
    remaining = (total - completed) / max(rate, 1e-9)
    print(
        f"Progress {completed}/{total} ({100.0 * completed / total:.1f}%) "
        f"elapsed={_duration(elapsed)} eta={_duration(remaining)}",
        flush=True,
    )


def _duration(seconds: float) -> str:
    if not math_is_finite(seconds):
        return "unknown"
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, remaining_seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    if minutes:
        return f"{minutes}m{remaining_seconds:02d}s"
    return f"{remaining_seconds}s"


def math_is_finite(value: float) -> bool:
    return value == value and value not in (float("inf"), float("-inf"))
