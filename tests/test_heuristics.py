"""Tests for lanelet-search heuristic functions."""

from pathlib import Path

from commonroad_search_planner.io.planning_problem_parser import (
    extract_goal_lanelet_ids,
    get_first_planning_problem,
)
from commonroad_search_planner.io.scenario_loader import (
    load_scenario,
)
from commonroad_search_planner.search.heuristics import (
    build_goal_distance_heuristic,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SCENARIO_PATH = (
    PROJECT_ROOT
    / "data"
    / "scenarios"
    / "USA_Peach-2_1_T-1.xml"
)


def test_goal_distance_heuristic_covers_all_lanelets() -> None:
    """Every lanelet should receive a heuristic value."""
    scenario, planning_problem_set = load_scenario(
        SCENARIO_PATH
    )

    planning_problem = get_first_planning_problem(
        planning_problem_set
    )

    goal_lanelet_ids = extract_goal_lanelet_ids(
        scenario,
        planning_problem,
    )

    heuristic_costs = build_goal_distance_heuristic(
        scenario,
        goal_lanelet_ids,
    )

    scenario_lanelet_ids = {
        int(lanelet.lanelet_id)
        for lanelet in scenario.lanelet_network.lanelets
    }

    assert set(heuristic_costs) == scenario_lanelet_ids


def test_goal_lanelets_have_zero_heuristic() -> None:
    """All goal lanelets should have a zero heuristic."""
    scenario, planning_problem_set = load_scenario(
        SCENARIO_PATH
    )

    planning_problem = get_first_planning_problem(
        planning_problem_set
    )

    goal_lanelet_ids = extract_goal_lanelet_ids(
        scenario,
        planning_problem,
    )

    heuristic_costs = build_goal_distance_heuristic(
        scenario,
        goal_lanelet_ids,
    )

    for goal_lanelet_id in goal_lanelet_ids:
        assert heuristic_costs[goal_lanelet_id] == 0.0


def test_all_heuristic_values_are_non_negative() -> None:
    """Heuristic values must not be negative."""
    scenario, planning_problem_set = load_scenario(
        SCENARIO_PATH
    )

    planning_problem = get_first_planning_problem(
        planning_problem_set
    )

    goal_lanelet_ids = extract_goal_lanelet_ids(
        scenario,
        planning_problem,
    )

    heuristic_costs = build_goal_distance_heuristic(
        scenario,
        goal_lanelet_ids,
    )

    assert all(
        value >= 0.0
        for value in heuristic_costs.values()
    )