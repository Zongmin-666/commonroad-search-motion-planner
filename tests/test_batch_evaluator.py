"""Tests for multi-scenario search evaluation."""

from pathlib import Path

import pytest

from commonroad_search_planner.evaluation.batch_evaluator import (
    SearchEvaluation,
    evaluate_scenario,
    write_evaluation_csv,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SCENARIO_PATH = (
    PROJECT_ROOT
    / "data"
    / "scenarios"
    / "USA_Peach-2_1_T-1.xml"
)


def test_evaluate_scenario_returns_all_algorithms() -> None:
    """One scenario should produce BFS, UCS, and A* results."""
    evaluations = evaluate_scenario(SCENARIO_PATH)

    assert len(evaluations) == 3

    assert {
        evaluation.algorithm
        for evaluation in evaluations
    } == {
        "BFS",
        "UCS",
        "A*",
    }

    assert all(
        evaluation.route_found
        for evaluation in evaluations
    )


def test_ucs_and_astar_have_equal_route_cost() -> None:
    """UCS and A* should find the same minimum route cost."""
    evaluations = evaluate_scenario(SCENARIO_PATH)

    evaluation_by_algorithm = {
        evaluation.algorithm: evaluation
        for evaluation in evaluations
    }

    ucs_cost = evaluation_by_algorithm[
        "UCS"
    ].weighted_cost

    astar_cost = evaluation_by_algorithm[
        "A*"
    ].weighted_cost

    assert ucs_cost is not None
    assert astar_cost is not None
    assert astar_cost == pytest.approx(ucs_cost)


def test_write_evaluation_csv(
    tmp_path: Path,
) -> None:
    """Evaluation rows should be written to a CSV file."""
    evaluations = (
        SearchEvaluation(
            scenario_id="TEST-1",
            scenario_file="TEST-1.xml",
            algorithm="BFS",
            route_found=True,
            lanelet_count=3,
            weighted_cost=10.0,
            expanded_nodes=4,
            visited_nodes=5,
            runtime_ms=0.5,
        ),
    )

    output_path = write_evaluation_csv(
        evaluations,
        tmp_path / "evaluation.csv",
    )

    csv_content = output_path.read_text(
        encoding="utf-8"
    )

    assert output_path.exists()
    assert "scenario_id" in csv_content
    assert "TEST-1" in csv_content
    assert "10.000000" in csv_content