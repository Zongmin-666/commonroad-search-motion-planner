"""Tests for lanelet graph construction."""

import pytest

from commonroad_search_planner.graph.lanelet_graph import (
    build_lanelet_graph,
    validate_lanelet_graph,
)
from commonroad_search_planner.io.planning_problem_parser import (
    LaneletTopology,
)


def create_topology() -> dict[int, LaneletTopology]:
    """Create a small synthetic lanelet topology."""
    return {
        1: LaneletTopology(
            lanelet_id=1,
            predecessor_ids=(),
            successor_ids=(2,),
            adjacent_left_id=3,
            adjacent_left_same_direction=True,
            adjacent_right_id=None,
            adjacent_right_same_direction=None,
        ),
        2: LaneletTopology(
            lanelet_id=2,
            predecessor_ids=(1,),
            successor_ids=(4,),
            adjacent_left_id=None,
            adjacent_left_same_direction=None,
            adjacent_right_id=None,
            adjacent_right_same_direction=None,
        ),
        3: LaneletTopology(
            lanelet_id=3,
            predecessor_ids=(),
            successor_ids=(4,),
            adjacent_left_id=None,
            adjacent_left_same_direction=None,
            adjacent_right_id=1,
            adjacent_right_same_direction=True,
        ),
        4: LaneletTopology(
            lanelet_id=4,
            predecessor_ids=(2, 3),
            successor_ids=(),
            adjacent_left_id=None,
            adjacent_left_same_direction=None,
            adjacent_right_id=None,
            adjacent_right_same_direction=None,
        ),
    }


def test_graph_contains_successor_edges() -> None:
    """Successor lanelets should become directed graph edges."""
    graph = build_lanelet_graph(
        create_topology(),
        include_lane_changes=False,
    )

    assert graph[1] == (2,)
    assert graph[2] == (4,)


def test_graph_includes_same_direction_lane_changes() -> None:
    """Same-direction adjacent lanelets should be optional edges."""
    graph = build_lanelet_graph(
        create_topology(),
        include_lane_changes=True,
    )

    assert graph[1] == (2, 3)
    assert graph[3] == (1, 4)


def test_invalid_graph_edge_is_rejected() -> None:
    """Edges to missing nodes should fail validation."""
    invalid_graph = {
        1: (2,),
    }

    with pytest.raises(ValueError):
        validate_lanelet_graph(invalid_graph)