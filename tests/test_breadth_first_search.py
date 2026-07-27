"""Tests for lanelet-level breadth-first search."""

from commonroad_search_planner.search.breadth_first_search import (
    breadth_first_search,
)

from pathlib import Path

from commonroad_search_planner.graph.lanelet_graph import (
    build_lanelet_graph,
)
from commonroad_search_planner.io.planning_problem_parser import (
    extract_goal_lanelet_ids,
    extract_lanelet_topology,
    get_first_planning_problem,
    summarize_planning_problem,
)
from commonroad_search_planner.io.scenario_loader import (
    load_scenario,
)

def test_bfs_finds_shortest_route_by_edge_count() -> None:
    """BFS should return the route with the fewest graph edges."""
    graph = {
        1: (2, 3),
        2: (4,),
        3: (5,),
        4: (6,),
        5: (7,),
        6: (),
        7: (6,),
    }

    result = breadth_first_search(
        graph,
        start_ids=(1,),
        goal_ids=(6,),
    )

    assert result.route_found
    assert result.path == (1, 2, 4, 6)


def test_bfs_handles_start_already_in_goal() -> None:
    """A start node which is also a goal should return one node."""
    graph = {
        1: (2,),
        2: (),
    }

    result = breadth_first_search(
        graph,
        start_ids=(1,),
        goal_ids=(1,),
    )

    assert result.path == (1,)
    assert result.expanded_nodes == 1


def test_bfs_returns_none_when_goal_is_unreachable() -> None:
    """An unreachable goal should not cause an exception."""
    graph = {
        1: (2,),
        2: (),
        3: (),
    }

    result = breadth_first_search(
        graph,
        start_ids=(1,),
        goal_ids=(3,),
    )

    assert not result.route_found
    assert result.path is None


PROJECT_ROOT = Path(__file__).resolve().parents[1]

ROUTE_SCENARIO_PATH = (
    PROJECT_ROOT
    / "data"
    / "scenarios"
    / "USA_Peach-2_1_T-1.xml"
)


def test_bfs_finds_nontrivial_route_in_official_scenario() -> None:
    """BFS should find a multi-lanelet route in the official scenario."""
    scenario, planning_problem_set = load_scenario(
        ROUTE_SCENARIO_PATH
    )

    planning_problem = get_first_planning_problem(
        planning_problem_set
    )

    summary = summarize_planning_problem(
        scenario,
        planning_problem,
    )

    goal_lanelet_ids = extract_goal_lanelet_ids(
        scenario,
        planning_problem,
    )

    topology = extract_lanelet_topology(scenario)
    graph = build_lanelet_graph(topology)

    result = breadth_first_search(
        graph=graph,
        start_ids=summary.initial_lanelet_ids,
        goal_ids=goal_lanelet_ids,
    )

    assert result.route_found
    assert result.path is not None
    assert len(result.path) > 1
    assert result.path[0] in summary.initial_lanelet_ids
    assert result.path[-1] in goal_lanelet_ids