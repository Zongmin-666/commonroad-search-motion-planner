"""Tests for planning-problem and lanelet parsing."""

from pathlib import Path

from commonroad_search_planner.io.planning_problem_parser import (
    extract_goal_lanelet_ids,
    extract_lanelet_topology,
    get_first_planning_problem,
    summarize_planning_problem,
)
from commonroad_search_planner.io.scenario_loader import (
    load_scenario,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SCENARIO_PATH = (
    PROJECT_ROOT
    / "data"
    / "scenarios"
    / "ZAM_Tutorial-1_1_T-1.xml"
)


def test_planning_problem_summary_can_be_created() -> None:
    """The initial state should be parsed successfully."""
    scenario, planning_problem_set = load_scenario(
        SCENARIO_PATH
    )

    planning_problem = get_first_planning_problem(
        planning_problem_set
    )

    summary = summarize_planning_problem(
        scenario,
        planning_problem,
    )

    assert len(summary.initial_position) == 2
    assert summary.initial_velocity >= 0.0
    assert summary.initial_time_step >= 0
    assert summary.number_of_goal_states > 0


def test_lanelet_topology_contains_all_lanelets() -> None:
    """Every lanelet should appear in the topology dictionary."""
    scenario, _ = load_scenario(SCENARIO_PATH)

    topology = extract_lanelet_topology(scenario)

    scenario_lanelet_ids = {
        int(lanelet.lanelet_id)
        for lanelet in scenario.lanelet_network.lanelets
    }

    assert set(topology) == scenario_lanelet_ids


def test_lanelet_connections_reference_existing_lanelets() -> None:
    """All connected lanelet IDs should exist in the scenario."""
    scenario, _ = load_scenario(SCENARIO_PATH)

    topology = extract_lanelet_topology(scenario)
    existing_ids = set(topology)

    for lanelet in topology.values():
        assert set(lanelet.predecessor_ids) <= existing_ids
        assert set(lanelet.successor_ids) <= existing_ids

        if lanelet.adjacent_left_id is not None:
            assert lanelet.adjacent_left_id in existing_ids

        if lanelet.adjacent_right_id is not None:
            assert lanelet.adjacent_right_id in existing_ids


def test_goal_region_can_be_mapped_to_lanelets() -> None:
    """The goal region should intersect at least one lanelet."""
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

    existing_lanelet_ids = {
        int(lanelet.lanelet_id)
        for lanelet in scenario.lanelet_network.lanelets
    }

    assert goal_lanelet_ids
    assert set(goal_lanelet_ids) <= existing_lanelet_ids