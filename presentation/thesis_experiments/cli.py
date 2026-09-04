from __future__ import annotations

import argparse
import csv
import os
import platform
import sys
import tempfile
from importlib import metadata, util
from pathlib import Path

from packaging.version import Version

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "brandi-dog-matplotlib"))

from .agents import required_artifacts
from .analysis import aggregate_all, aggregate_suite, generate_figures
from .migrations import prepare_paired_ppo_ablation
from .runner import run_suite, suite_tasks, tasks_for_shard
from .storage import DEFAULT_OUTPUT_ROOT, completed_task_ids, read_jsonl, suite_directory
from .suites import SUITE_NAMES, build_suite
from .transfer import merge_suite_results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Reproducible experiment runner for the Brändi Dog thesis evaluation."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    doctor = subparsers.add_parser("doctor", help="Check dependencies, model files, and PPO logs.")
    doctor.add_argument(
        "--runtime-only",
        action="store_true",
        help="Check only what is required to execute suites on a worker machine.",
    )

    plan = subparsers.add_parser("plan", help="Print the selected experiment design without running it.")
    _add_suite_argument(plan)
    plan.add_argument("--smoke", action="store_true", help="Show the one-game-per-cell smoke plan.")

    run = subparsers.add_parser("run", help="Run or resume an experiment suite.")
    _add_suite_argument(run)
    run.add_argument("--workers", type=int, default=_default_workers())
    run.add_argument("--smoke", action="store_true", help="Run one capped game per experiment cell.")
    run.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    _add_shard_arguments(run)

    status = subparsers.add_parser("status", help="Show completed, failed, and pending games.")
    _add_suite_argument(status)
    status.add_argument("--smoke", action="store_true")
    status.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    _add_shard_arguments(status)

    prepare_ppo = subparsers.add_parser(
        "prepare-ppo-ablation",
        help="Safely extend a legacy one-cell PPO ablation with the paired PPO cell.",
    )
    prepare_ppo.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)

    aggregate = subparsers.add_parser("aggregate", help="Build summary CSV files and figures.")
    _add_suite_argument(aggregate)
    aggregate.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)

    merge = subparsers.add_parser(
        "merge",
        help="Merge manifest-compatible raw results from another machine.",
    )
    _add_suite_argument(merge)
    merge.add_argument("--source-root", type=Path, required=True)
    merge.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "doctor":
        return _doctor(runtime_only=args.runtime_only)
    if args.command == "plan":
        _print_plan(args.suite, args.smoke)
        return 0
    if args.command == "run":
        return _run(
            args.suite,
            args.smoke,
            args.workers,
            args.output_root.resolve(),
            args.shard_count,
            args.shard_index,
        )
    if args.command == "status":
        _status(
            args.suite,
            args.smoke,
            args.output_root.resolve(),
            args.shard_count,
            args.shard_index,
        )
        return 0
    if args.command == "prepare-ppo-ablation":
        result = prepare_paired_ppo_ablation(args.output_root.resolve())
        print(
            f"PPO ablation {result['status']}: preserved={result['preserved_results']} "
            f"pending={result['pending_games']} target={result['target_games']} "
            f"directory={result['directory']}"
        )
        return 0
    if args.command == "aggregate":
        if args.suite == "all":
            rows = aggregate_all(args.output_root.resolve())
        else:
            rows = aggregate_suite(args.suite, args.output_root.resolve())
            generate_figures(args.output_root.resolve(), suite_names=(args.suite,))
        print(f"Wrote {len(rows)} aggregate rows under {args.output_root.resolve()}")
        return 0
    if args.command == "merge":
        return _merge(args.suite, args.source_root.resolve(), args.output_root.resolve())
    raise AssertionError(f"Unhandled command: {args.command}")


def _add_suite_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--suite", choices=("all", *SUITE_NAMES), default="all")


def _add_shard_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--shard-count", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)


def _selected_suites(name: str, smoke: bool = False):
    names = SUITE_NAMES if name == "all" else (name,)
    return [build_suite(item, smoke=smoke) for item in names]


def _print_plan(name: str, smoke: bool) -> None:
    grand_total = 0
    for suite in _selected_suites(name, smoke):
        print(f"\n{suite.name}: {suite.description}")
        for cell in suite.cells:
            options = ", ".join(f"{key}={value}" for key, value in cell.tags.items())
            suffix = f" [{options}]" if options else ""
            print(
                f"  {cell.cell_id:<30} {cell.games:>5} games  "
                f"{cell.team_x.label} vs {cell.team_y.label}{suffix}"
            )
        print(f"  suite total: {suite.total_games} games")
        grand_total += suite.total_games
    if len(_selected_suites(name, smoke)) > 1:
        print(f"\nGrand total: {grand_total} games")


def _run(
    name: str,
    smoke: bool,
    workers: int,
    output_root: Path,
    shard_count: int,
    shard_index: int,
) -> int:
    if workers < 1:
        raise ValueError("--workers must be at least one")
    failures = 0
    for suite in _selected_suites(name, smoke):
        if suite.name.startswith("mc-latency") and shard_count != 1:
            raise ValueError("mc-latency must run unsharded on one machine")
        suite_workers = 1 if suite.name.startswith("mc-latency") else workers
        if suite_workers != workers:
            print("mc-latency is forced to one worker so its timing measurements remain interpretable.")
        result = run_suite(
            suite,
            output_root,
            suite_workers,
            shard_count=shard_count,
            shard_index=shard_index,
        )
        failures += result["failed"]
    return 1 if failures else 0


def _status(
    name: str,
    smoke: bool,
    output_root: Path,
    shard_count: int,
    shard_index: int,
) -> None:
    print(f"Output root: {output_root}")
    for suite in _selected_suites(name, smoke):
        directory = suite_directory(output_root, suite.name)
        selected_ids = {
            task.task_id
            for task in tasks_for_shard(suite_tasks(suite), shard_count, shard_index)
        }
        completed = len(completed_task_ids(directory) & selected_ids)
        errors = len(read_jsonl(directory / "errors.jsonl"))
        selected = len(selected_ids)
        pending = max(0, selected - completed)
        percentage = 100.0 * completed / selected if selected else 100.0
        print(
            f"{suite.name:<28} shard={shard_index + 1}/{shard_count} "
            f"completed={completed:>5}/{selected:<5} "
            f"({percentage:>6.2f}%) pending={pending:<5} errors={errors}"
        )


def _merge(name: str, source_root: Path, output_root: Path) -> int:
    for suite in _selected_suites(name):
        source_directory = suite_directory(source_root, suite.name)
        if not source_directory.exists() and name == "all":
            continue
        result = merge_suite_results(suite, source_root, output_root)
        print(
            f"Merged {suite.name}: added={result['added_results']} "
            f"duplicates={result['duplicate_results']} "
            f"destination={result['destination_results']}/{suite.total_games} "
            f"errors_added={result['added_errors']}"
        )
    return 0


def _doctor(runtime_only: bool = False) -> int:
    failures: list[str] = []
    print(f"Python: {platform.python_version()} ({sys.executable})")
    print(f"Platform: {platform.platform()}")
    print(f"Logical CPUs: {os.cpu_count() or 'unknown'}")

    minimum_versions = {
        "numpy": "1.23.2",
        "torch": "2.0",
    }
    if not runtime_only:
        minimum_versions.update(
            {
                "scipy": "1.9",
                "pandas": "1.5",
                "matplotlib": "3.6",
                "seaborn": "0.12",
            }
        )
    for module_name, minimum in minimum_versions.items():
        try:
            if util.find_spec(module_name) is None:
                raise ModuleNotFoundError(module_name)
            version = metadata.version(module_name)
            if Version(version) < Version(minimum):
                problem = f"dependency {module_name} {version} is older than required {minimum}"
                failures.append(problem)
                print(f"Dependency {module_name:<10} OUTDATED ({version}; requires >= {minimum})")
            else:
                print(f"Dependency {module_name:<10} OK ({version})")
        except Exception as exc:
            failures.append(f"dependency {module_name}: {exc}")
            print(f"Dependency {module_name:<10} MISSING ({exc})")

    for artifact_name, path in required_artifacts().items():
        if path.is_file():
            print(f"Artifact   {artifact_name:<38} OK ({path})")
        else:
            failures.append(f"missing artifact: {path}")
            print(f"Artifact   {artifact_name:<38} MISSING ({path})")

    if runtime_only:
        if failures:
            print("\nRuntime doctor found problems:")
            for failure in failures:
                print(f"  - {failure}")
            return 1
        print("\nAll experiment runtime prerequisites are available.")
        return 0

    from .analysis import PPO_RUN

    expected_columns = {
        "training_metrics.csv": {"update", "games_completed", "batch_win_rate"},
        "evaluation_metrics.csv": {"evaluation", "phase", "policy", "opponent", "win_rate"},
        "evaluation_games.csv": {
            "evaluation",
            "phase",
            "policy",
            "opponent",
            "game_index",
            "won",
        },
    }
    for filename, required in expected_columns.items():
        path = PPO_RUN / filename
        problem = _check_csv(path, required)
        if problem:
            failures.append(problem)
            print(f"PPO log    {filename:<38} INVALID ({problem})")
        else:
            print(f"PPO log    {filename:<38} OK ({path})")

    game_log_problem = _check_ppo_game_groups(PPO_RUN / "evaluation_games.csv")
    if game_log_problem:
        failures.append(game_log_problem)
        print(f"PPO groups {'evaluation_games.csv':<38} INVALID ({game_log_problem})")
    else:
        print(f"PPO groups {'evaluation_games.csv':<38} OK (500 validation / 2000 final)")

    if failures:
        print("\nDoctor found problems:")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print("\nAll experiment prerequisites are available.")
    return 0


def _check_csv(path: Path, required: set[str]) -> str | None:
    if not path.is_file():
        return f"missing file: {path}"
    with path.open(encoding="utf-8", newline="") as source:
        fieldnames = set(csv.DictReader(source).fieldnames or ())
    missing = sorted(required - fieldnames)
    return f"missing columns {missing}" if missing else None


def _check_ppo_game_groups(path: Path) -> str | None:
    if not path.is_file():
        return f"missing file: {path}"
    groups: dict[tuple[str, str, str, str], set[str]] = {}
    duplicate_rows = 0
    with path.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            group = (row["evaluation"], row["phase"], row["policy"], row["opponent"])
            indexes = groups.setdefault(group, set())
            if row["game_index"] in indexes:
                duplicate_rows += 1
            indexes.add(row["game_index"])
    malformed = []
    for group, indexes in groups.items():
        expected = 2_000 if group[1] == "final_evaluation" else 500
        if len(indexes) != expected:
            malformed.append(f"{group}={len(indexes)}, expected {expected}")
    if duplicate_rows:
        malformed.append(f"{duplicate_rows} duplicate game keys")
    return "; ".join(malformed) if malformed else None


def _default_workers() -> int:
    cpu_count = os.cpu_count() or 1
    return max(1, min(4, cpu_count - 1 if cpu_count > 1 else 1))


if __name__ == "__main__":
    raise SystemExit(main())
