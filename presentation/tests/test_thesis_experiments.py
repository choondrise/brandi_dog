from __future__ import annotations

import tempfile
import unittest
import random
from pathlib import Path

from presentation.thesis_experiments.game import _assignment, _build_agents, run_game_task
from presentation.thesis_experiments.analysis import (
    _ppo_ablation_outcomes,
    _ppo_ablation_secondary_metrics,
    _ppo_ablation_test,
)
from presentation.thesis_experiments.migrations import prepare_paired_ppo_ablation
from presentation.thesis_experiments.models import AgentSpec, ExperimentCell, ExperimentSuite, GameTask, TeamSpec
from presentation.thesis_experiments.runner import suite_tasks, tasks_for_shard
from presentation.thesis_experiments.statistics import (
    bradley_terry_ratings,
    bootstrap_mean_interval,
    holm_adjust,
    mcnemar_exact,
    paired_win_difference,
    wilson_interval,
)
from presentation.thesis_experiments.storage import append_result, completed_task_ids, initialize_suite, read_jsonl
from presentation.thesis_experiments.suites import SUITE_NAMES, build_suite, legacy_ppo_ablation_suite
from presentation.thesis_experiments.transfer import merge_suite_results


class ThesisExperimentTests(unittest.TestCase):
    def test_suite_design_has_expected_cell_and_game_counts(self) -> None:
        expected = {
            "ppo-ablation": (2, 4_000),
            "main-agents": (7, 6_200),
            "mixed-teams": (15, 3_750),
            "mc-rollout-policy": (9, 2_250),
            "mc-budget": (10, 2_000),
            "mc-latency": (10, 50),
        }
        self.assertEqual(set(SUITE_NAMES), set(expected))
        for name, (cell_count, game_count) in expected.items():
            suite = build_suite(name)
            self.assertEqual(len(suite.cells), cell_count)
            self.assertEqual(suite.total_games, game_count)

    def test_mc_rollout_policy_suite_uses_only_thesis_policies(self) -> None:
        suite = build_suite("mc-rollout-policy")
        by_policy: dict[str, int] = {}
        for cell in suite.cells:
            policy = str(cell.tags["rollout_policy"])
            by_policy[policy] = by_policy.get(policy, 0) + 1
        self.assertEqual(
            by_policy,
            {"random": 3, "advanced_heuristic": 3, "ppo": 3},
        )

    def test_monte_carlo_specs_cannot_override_the_standard_swap_policy(self) -> None:
        for suite_name in SUITE_NAMES:
            suite = build_suite(suite_name)
            for cell in suite.cells:
                specs = (
                    cell.team_x.first,
                    cell.team_x.second,
                    cell.team_y.first,
                    cell.team_y.second,
                )
                for spec in specs:
                    if spec.kind == "monte_carlo":
                        self.assertNotIn("swap_policy", spec.options)

    def test_ppo_ablation_matches_existing_final_test_seed_and_side_schedule(self) -> None:
        suite = build_suite("ppo-ablation")
        self.assertEqual([cell.cell_id for cell in suite.cells], ["ranking_vs_heuristic", "ppo_vs_heuristic"])
        task_groups = [
            [GameTask(suite.name, suite.root_seed, cell, index) for index in range(cell.games)]
            for cell in suite.cells
        ]
        for tasks in task_groups:
            self.assertEqual(tasks[0].game_seed, 20_000_001)
            self.assertEqual(tasks[-1].game_seed, 20_002_000)
            self.assertEqual([_assignment(task)["side_x"].value for task in tasks[:4]], ["A", "B", "A", "B"])
        for supervised, ppo in zip(*task_groups):
            self.assertEqual(supervised.game_seed, ppo.game_seed)
            self.assertEqual(_assignment(supervised)["side_x"], _assignment(ppo)["side_x"])
            self.assertEqual(_assignment(supervised)["x_reversed"], _assignment(ppo)["x_reversed"])

    def test_smoke_suite_caps_each_cell_at_one_short_game(self) -> None:
        suite = build_suite("main-agents", smoke=True)
        self.assertEqual(suite.total_games, len(suite.cells))
        self.assertTrue(all(cell.games == 1 and cell.max_turns == 20 for cell in suite.cells))

    def test_ppo_ablation_reuses_the_original_evaluator_rng_schedule(self) -> None:
        suite = build_suite("ppo-ablation", smoke=True)
        for cell in suite.cells:
            task = GameTask(suite.name, suite.root_seed, cell, 0)
            assignment = _assignment(task)
            agents = _build_agents(task, assignment)
            x_players = [player for player in agents if agents[player].__class__.__name__ == "DeepLearningAgent"]
            self.assertEqual(len(x_players), 2)
            self.assertIs(agents[x_players[0]], agents[x_players[1]])

            shared = agents[x_players[0]]
            self.assertEqual(shared.fallback_agent.rng.getstate(), random.Random(task.game_seed + 223).getstate())
            self.assertEqual(shared.candidate_agent.rng.getstate(), random.Random(task.game_seed + 224).getstate())
            for player, agent in agents.items():
                if player in x_players:
                    continue
                expected = random.Random(task.game_seed + 101 + int(player) * 31)
                self.assertEqual(agent.rng.getstate(), expected.getstate())

    def test_ppo_ablation_aggregation_uses_paired_suite_rows(self) -> None:
        rows = []
        supervised_outcomes = (False, True, False, True)
        ppo_outcomes = (True, True, False, False)
        for cell_id, outcomes in (
            ("ranking_vs_heuristic", supervised_outcomes),
            ("ppo_vs_heuristic", ppo_outcomes),
        ):
            for game_index, won in enumerate(outcomes):
                rows.append(
                    {
                        "cell_id": cell_id,
                        "game_index": game_index,
                        "seed": 20_000_001 + game_index,
                        "capped": False,
                        "x_won": won,
                        "team_x_side": "A" if game_index % 4 in (0, 2) else "B",
                        "team_x_order_reversed": game_index % 4 in (2, 3),
                        "team_y_order_reversed": game_index % 4 in (2, 3),
                        "turns": 100 + game_index + (10 if cell_id == "ppo_vs_heuristic" else 0),
                        "team_x": {
                            "captures": game_index,
                            "discards": 2 * game_index,
                            "average_safe_pawns": 1.0 + game_index,
                            "safe_entries": 3 + game_index,
                        },
                    }
                )
        result = _ppo_ablation_test(rows)[0]
        self.assertEqual(result["paired_games"], 4)
        self.assertEqual(result["ppo_wins"], 2)
        self.assertEqual(result["supervised_wins"], 2)
        self.assertEqual(result["ppo_only_wins"], 1)
        self.assertEqual(result["supervised_only_wins"], 1)
        self.assertEqual(result["changed_outcomes"], 2)
        self.assertEqual(result["paired_difference"], 0.0)
        outcomes = _ppo_ablation_outcomes(rows)
        self.assertEqual(
            [row["change"] for row in outcomes],
            ["ppo_gain", "both_win", "both_loss", "ppo_loss"],
        )
        secondary = {row["metric"]: row for row in _ppo_ablation_secondary_metrics(rows)}
        self.assertEqual(secondary["average_game_length"]["paired_games"], 4)
        self.assertEqual(secondary["average_game_length"]["paired_difference"], 10.0)
        self.assertEqual(secondary["captures"]["paired_difference"], 0.0)

    def test_legacy_ppo_ablation_manifest_is_safely_upgraded(self) -> None:
        legacy = legacy_ppo_ablation_suite()
        task = GameTask(legacy.name, legacy.root_seed, legacy.cells[0], 0)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = initialize_suite(root, legacy)
            append_result(
                directory,
                {
                    "task_id": task.task_id,
                    "suite": task.suite_name,
                    "cell_id": task.cell.cell_id,
                    "game_index": task.game_index,
                    "seed": task.game_seed,
                    "team_x_side": "A",
                    "team_x_order_reversed": False,
                    "team_y_order_reversed": False,
                },
            )

            migrated = prepare_paired_ppo_ablation(root)
            repeated = prepare_paired_ppo_ablation(root)
            self.assertEqual(migrated["status"], "migrated")
            self.assertEqual(migrated["preserved_results"], 1)
            self.assertEqual(migrated["pending_games"], 3_999)
            self.assertEqual(repeated["status"], "already_prepared")
            self.assertEqual(completed_task_ids(directory), {task.task_id})
            self.assertEqual(len(read_jsonl(directory / "games.jsonl")), 1)
            self.assertTrue((directory / "manifest.before-paired-ablation.json").is_file())
            self.assertTrue((directory / "paired_ablation_migration.json").is_file())
            initialize_suite(root, build_suite("ppo-ablation"))

    def test_statistics_are_deterministic_and_paired_by_key(self) -> None:
        low, high = wilson_interval(50, 100)
        self.assertAlmostEqual(low, 0.4038, places=3)
        self.assertAlmostEqual(high, 0.5962, places=3)

        first = bootstrap_mean_interval([1.0, 2.0, 3.0, 4.0], samples=500, seed=7)
        second = bootstrap_mean_interval([1.0, 2.0, 3.0, 4.0], samples=500, seed=7)
        self.assertEqual(first, second)

        left = {1: True, 2: True, 3: False, 4: True}
        right = {1: False, 2: True, 3: False, 4: False}
        paired = paired_win_difference(left, right, samples=500, seed=7)
        exact = mcnemar_exact(left, right)
        self.assertEqual(paired["pairs"], 4)
        self.assertEqual(paired["difference"], 0.5)
        self.assertEqual(exact["left_only_wins"], 2)
        self.assertEqual(exact["right_only_wins"], 0)
        self.assertEqual(holm_adjust([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])

    def test_bradley_terry_is_finite_under_complete_separation(self) -> None:
        matches = [
            ("strong", "weak", True),
            ("strong", "weak", True),
            ("middle", "weak", True),
            ("strong", "middle", True),
            ("strong", "middle", False),
        ]
        ratings = bradley_terry_ratings(matches, bootstrap_samples=20, seed=7)
        by_agent = {row["agent"]: row for row in ratings}
        self.assertEqual(set(by_agent), {"strong", "middle", "weak"})
        for row in ratings:
            self.assertTrue(all(abs(float(row[key])) < 10_000 for key in ("rating", "ci95_low", "ci95_high")))
        self.assertGreater(float(by_agent["strong"]["rating"]), float(by_agent["weak"]["rating"]))

    def test_manifest_is_immutable_and_results_are_resume_safe(self) -> None:
        suite = _tiny_suite(max_turns=1)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            directory = initialize_suite(root, suite)
            append_result(directory, {"task_id": "tiny:000000", "winner": None})
            self.assertEqual(completed_task_ids(directory), {"tiny:000000"})

            changed = ExperimentSuite(
                name=suite.name,
                description=suite.description,
                root_seed=suite.root_seed,
                cells=(
                    ExperimentCell(
                        cell_id="tiny",
                        label="changed",
                        team_x=suite.cells[0].team_x,
                        team_y=suite.cells[0].team_y,
                        games=2,
                        seed_offset=100,
                    ),
                ),
            )
            with self.assertRaises(RuntimeError):
                initialize_suite(root, changed)

    def test_shards_are_disjoint_and_cover_every_task(self) -> None:
        tasks = suite_tasks(build_suite("mixed-teams"))
        first = tasks_for_shard(tasks, shard_count=2, shard_index=0)
        second = tasks_for_shard(tasks, shard_count=2, shard_index=1)
        first_ids = {task.task_id for task in first}
        second_ids = {task.task_id for task in second}
        self.assertFalse(first_ids & second_ids)
        self.assertEqual(first_ids | second_ids, {task.task_id for task in tasks})
        for shard in (first, second):
            by_cell: dict[str, list[GameTask]] = {}
            for task in shard:
                by_cell.setdefault(task.cell.cell_id, []).append(task)
            for cell_tasks in by_cell.values():
                side_a = sum(_assignment(task)["side_x"].value == "A" for task in cell_tasks)
                side_b = len(cell_tasks) - side_a
                self.assertEqual(side_a, side_b)

    def test_remote_result_merge_is_manifest_checked_and_idempotent(self) -> None:
        suite = _tiny_suite(max_turns=1)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source_root = root / "source"
            destination_root = root / "destination"
            source_directory = initialize_suite(source_root, suite)
            append_result(source_directory, {"task_id": "tiny:000000", "winner": None})

            first = merge_suite_results(suite, source_root, destination_root)
            second = merge_suite_results(suite, source_root, destination_root)
            self.assertEqual(first["added_results"], 1)
            self.assertEqual(second["added_results"], 0)
            self.assertEqual(second["duplicate_results"], 1)
            self.assertEqual(
                completed_task_ids(destination_root / suite.name),
                {"tiny:000000"},
            )

    def test_runner_observes_a_capped_game_without_assigning_a_winner(self) -> None:
        suite = _tiny_suite(max_turns=1)
        task = GameTask(suite.name, suite.root_seed, suite.cells[0], 0)
        result = run_game_task(task)
        self.assertTrue(result["capped"])
        self.assertIsNone(result["winner_side"])
        self.assertIsNone(result["x_won"])
        self.assertEqual(set(result["agents"]), {"A1", "A2", "B1", "B2"})


def _tiny_suite(max_turns: int) -> ExperimentSuite:
    random_agent = AgentSpec(kind="random", label="Random")
    random_team = TeamSpec(random_agent, random_agent, "Random + Random")
    return ExperimentSuite(
        name="tiny-suite",
        description="Test suite",
        root_seed=1,
        cells=(
            ExperimentCell(
                cell_id="tiny",
                label="Tiny game",
                team_x=random_team,
                team_y=random_team,
                games=1,
                seed_offset=100,
                max_turns=max_turns,
                capture_latencies=True,
            ),
        ),
    )


if __name__ == "__main__":
    unittest.main()
