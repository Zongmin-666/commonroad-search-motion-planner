"""Tests for lanelet-level breadth-first search."""

from commonroad_search_planner.search.breadth_first_search import (
    breadth_first_search,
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