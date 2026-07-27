"""Tests for A* lanelet route search."""

import pytest

from commonroad_search_planner.graph.weighted_lanelet_graph import (
    LaneletEdge,
)
from commonroad_search_planner.search.a_star_search import (
    a_star_search,
)
from commonroad_search_planner.search.uniform_cost_search import (
    uniform_cost_search,
)


def create_weighted_graph() -> dict[
    int,
    tuple[LaneletEdge, ...],
]:
    """Create a graph with one clearly preferable route."""
    return {
        1: (
            LaneletEdge(
                target_id=2,
                cost=1.0,
                maneuver="follow",
            ),
            LaneletEdge(
                target_id=3,
                cost=1.0,
                maneuver="follow",
            ),
        ),
        2: (
            LaneletEdge(
                target_id=4,
                cost=1.0,
                maneuver="follow",
            ),
        ),
        3: (
            LaneletEdge(
                target_id=5,
                cost=1.0,
                maneuver="follow",
            ),
        ),
        4: (
            LaneletEdge(
                target_id=6,
                cost=10.0,
                maneuver="follow",
            ),
        ),
        5: (
            LaneletEdge(
                target_id=6,
                cost=1.0,
                maneuver="follow",
            ),
        ),
        6: (),
    }


def create_informed_heuristic() -> dict[int, float]:
    """Create an admissible goal-directed heuristic."""
    return {
        1: 3.0,
        2: 11.0,
        3: 2.0,
        4: 10.0,
        5: 1.0,
        6: 0.0,
    }


def test_astar_finds_lowest_cost_route() -> None:
    """A* should find the lowest-cost route."""
    result = a_star_search(
        graph=create_weighted_graph(),
        start_ids=(1,),
        goal_ids=(6,),
        heuristic_costs=create_informed_heuristic(),
    )

    assert result.route_found
    assert result.path == (1, 3, 5, 6)
    assert result.total_cost == 3.0


def test_astar_expands_fewer_nodes_than_ucs() -> None:
    """An informative heuristic should reduce expansions."""
    graph = create_weighted_graph()

    ucs_result = uniform_cost_search(
        graph=graph,
        start_ids=(1,),
        goal_ids=(6,),
    )

    astar_result = a_star_search(
        graph=graph,
        start_ids=(1,),
        goal_ids=(6,),
        heuristic_costs=create_informed_heuristic(),
    )

    assert astar_result.total_cost == ucs_result.total_cost
    assert astar_result.expanded_nodes < ucs_result.expanded_nodes


def test_zero_heuristic_matches_ucs() -> None:
    """A* with a zero heuristic should behave like UCS."""
    graph = create_weighted_graph()

    zero_heuristic = {
        lanelet_id: 0.0
        for lanelet_id in graph
    }

    ucs_result = uniform_cost_search(
        graph=graph,
        start_ids=(1,),
        goal_ids=(6,),
    )

    astar_result = a_star_search(
        graph=graph,
        start_ids=(1,),
        goal_ids=(6,),
        heuristic_costs=zero_heuristic,
    )

    assert astar_result.path == ucs_result.path
    assert astar_result.total_cost == ucs_result.total_cost


def test_negative_heuristic_is_rejected() -> None:
    """A negative heuristic value should raise an error."""
    graph = create_weighted_graph()
    invalid_heuristic = create_informed_heuristic()
    invalid_heuristic[1] = -1.0

    with pytest.raises(ValueError):
        a_star_search(
            graph=graph,
            start_ids=(1,),
            goal_ids=(6,),
            heuristic_costs=invalid_heuristic,
        )