"""Tests for uniform-cost lanelet route search."""

from commonroad_search_planner.graph.weighted_lanelet_graph import (
    LaneletEdge,
    calculate_route_cost,
)
from commonroad_search_planner.search.uniform_cost_search import (
    uniform_cost_search,
)


def create_weighted_graph() -> dict[
    int,
    tuple[LaneletEdge, ...],
]:
    """Create a graph where the fewest-edge route is expensive."""
    return {
        1: (
            LaneletEdge(
                target_id=2,
                cost=10.0,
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
                target_id=5,
                cost=10.0,
                maneuver="follow",
            ),
        ),
        3: (
            LaneletEdge(
                target_id=4,
                cost=1.0,
                maneuver="follow",
            ),
        ),
        4: (
            LaneletEdge(
                target_id=5,
                cost=1.0,
                maneuver="follow",
            ),
        ),
        5: (),
    }


def test_ucs_finds_lowest_cost_route() -> None:
    """UCS should prefer lower cost over fewer graph edges."""
    graph = create_weighted_graph()

    result = uniform_cost_search(
        graph=graph,
        start_ids=(1,),
        goal_ids=(5,),
    )

    assert result.route_found
    assert result.path == (1, 3, 4, 5)
    assert result.total_cost == 3.0


def test_ucs_handles_start_already_in_goal() -> None:
    """A start node which is also a goal has zero cost."""
    graph = create_weighted_graph()

    result = uniform_cost_search(
        graph=graph,
        start_ids=(1,),
        goal_ids=(1,),
    )

    assert result.path == (1,)
    assert result.total_cost == 0.0
    assert result.expanded_nodes == 1


def test_ucs_returns_infinite_cost_when_unreachable() -> None:
    """An unreachable goal should return no route."""
    graph = {
        1: (
            LaneletEdge(
                target_id=2,
                cost=1.0,
                maneuver="follow",
            ),
        ),
        2: (),
        3: (),
    }

    result = uniform_cost_search(
        graph=graph,
        start_ids=(1,),
        goal_ids=(3,),
    )

    assert not result.route_found
    assert result.path is None


def test_route_cost_is_accumulated_correctly() -> None:
    """The route cost should equal the sum of its edges."""
    graph = create_weighted_graph()

    cost = calculate_route_cost(
        graph,
        route=(1, 3, 4, 5),
    )

    assert cost == 3.0