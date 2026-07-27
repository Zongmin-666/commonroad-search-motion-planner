"""Tests for weighted lanelet-graph utilities."""

import numpy as np
import pytest

from commonroad_search_planner.graph.weighted_lanelet_graph import (
    LaneletEdge,
    calculate_polyline_length,
    validate_weighted_lanelet_graph,
)


def test_polyline_length_is_calculated_correctly() -> None:
    """Polyline length should equal the sum of segment lengths."""
    vertices = np.array(
        [
            [0.0, 0.0],
            [3.0, 4.0],
            [6.0, 8.0],
        ]
    )

    assert calculate_polyline_length(vertices) == 10.0


def test_positive_weighted_graph_is_valid() -> None:
    """A graph with positive finite edge costs should pass."""
    graph = {
        1: (
            LaneletEdge(
                target_id=2,
                cost=5.0,
                maneuver="follow",
            ),
        ),
        2: (),
    }

    validate_weighted_lanelet_graph(graph)


def test_non_positive_edge_cost_is_rejected() -> None:
    """Zero or negative edge costs should be rejected."""
    graph = {
        1: (
            LaneletEdge(
                target_id=2,
                cost=0.0,
                maneuver="follow",
            ),
        ),
        2: (),
    }

    with pytest.raises(ValueError):
        validate_weighted_lanelet_graph(graph)