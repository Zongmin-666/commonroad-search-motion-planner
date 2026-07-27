"""Weighted lanelet-graph construction for cost-based route search."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from typing import TypeAlias

import numpy as np
from commonroad.scenario.scenario import Scenario

from commonroad_search_planner.io.planning_problem_parser import (
    LaneletTopology,
)


@dataclass(frozen=True, slots=True)
class LaneletEdge:
    """A directed connection between two lanelets."""

    target_id: int
    cost: float
    maneuver: str


WeightedLaneletGraph: TypeAlias = dict[
    int,
    tuple[LaneletEdge, ...],
]


def calculate_polyline_length(
    vertices: np.ndarray,
) -> float:
    """Calculate the length of a two-dimensional polyline."""
    points = np.asarray(vertices, dtype=float)

    if points.ndim != 2 or points.shape[1] < 2:
        raise ValueError(
            "Polyline vertices must have shape (n, 2) or greater."
        )

    if len(points) < 2:
        return 0.0

    segment_vectors = np.diff(points[:, :2], axis=0)
    segment_lengths = np.linalg.norm(
        segment_vectors,
        axis=1,
    )

    return float(np.sum(segment_lengths))


def calculate_lanelet_length(
    scenario: Scenario,
    lanelet_id: int,
) -> float:
    """Calculate the centerline length of one lanelet."""
    lanelet = scenario.lanelet_network.find_lanelet_by_id(
        lanelet_id
    )

    length = calculate_polyline_length(
        lanelet.center_vertices
    )

    if length <= 0.0:
        raise ValueError(
            f"Lanelet {lanelet_id} has a non-positive length."
        )

    return length


def build_weighted_lanelet_graph(
    scenario: Scenario,
    topology: Mapping[int, LaneletTopology],
    *,
    include_lane_changes: bool = True,
    lane_change_penalty: float = 15.0,
) -> WeightedLaneletGraph:
    """Build a directed lanelet graph with transition costs.

    Successor transitions use the length of the target lanelet.

    Same-direction lane changes use the target-lanelet length plus
    an additional lane-change penalty.

    Args:
        scenario:
            Loaded CommonRoad scenario.
        topology:
            Extracted lanelet-connectivity information.
        include_lane_changes:
            Whether same-direction adjacent lanelets are connected.
        lane_change_penalty:
            Additional cost assigned to every lane change.

    Returns:
        Weighted directed lanelet graph.

    Raises:
        ValueError:
            If the penalty is negative or a connection is invalid.
    """
    if lane_change_penalty < 0.0:
        raise ValueError(
            "The lane-change penalty must not be negative."
        )

    existing_ids = set(topology)
    graph: WeightedLaneletGraph = {}

    for lanelet_id in sorted(topology):
        lanelet = topology[lanelet_id]
        edges_by_target: dict[int, LaneletEdge] = {}

        for successor_id in lanelet.successor_ids:
            if successor_id not in existing_ids:
                raise ValueError(
                    f"Lanelet {lanelet_id} references unknown "
                    f"successor {successor_id}."
                )

            edge = LaneletEdge(
                target_id=successor_id,
                cost=calculate_lanelet_length(
                    scenario,
                    successor_id,
                ),
                maneuver="follow",
            )

            edges_by_target[successor_id] = edge

        if include_lane_changes:
            adjacent_connections = (
                (
                    lanelet.adjacent_left_id,
                    lanelet.adjacent_left_same_direction,
                    "lane_change_left",
                ),
                (
                    lanelet.adjacent_right_id,
                    lanelet.adjacent_right_same_direction,
                    "lane_change_right",
                ),
            )

            for (
                adjacent_id,
                same_direction,
                maneuver,
            ) in adjacent_connections:
                if (
                    adjacent_id is None
                    or same_direction is not True
                ):
                    continue

                if adjacent_id not in existing_ids:
                    raise ValueError(
                        f"Lanelet {lanelet_id} references unknown "
                        f"adjacent lanelet {adjacent_id}."
                    )

                edge = LaneletEdge(
                    target_id=adjacent_id,
                    cost=(
                        calculate_lanelet_length(
                            scenario,
                            adjacent_id,
                        )
                        + lane_change_penalty
                    ),
                    maneuver=maneuver,
                )

                existing_edge = edges_by_target.get(
                    adjacent_id
                )

                if (
                    existing_edge is None
                    or edge.cost < existing_edge.cost
                ):
                    edges_by_target[adjacent_id] = edge

        graph[lanelet_id] = tuple(
            sorted(
                edges_by_target.values(),
                key=lambda edge: edge.target_id,
            )
        )

    validate_weighted_lanelet_graph(graph)
    return graph


def validate_weighted_lanelet_graph(
    graph: Mapping[int, Sequence[LaneletEdge]],
) -> None:
    """Validate nodes, targets, and edge costs."""
    if not graph:
        raise ValueError(
            "The weighted lanelet graph must not be empty."
        )

    node_ids = set(graph)

    for source_id, edges in graph.items():
        for edge in edges:
            if edge.target_id not in node_ids:
                raise ValueError(
                    f"Node {source_id} references unknown "
                    f"target {edge.target_id}."
                )

            if not isfinite(edge.cost) or edge.cost <= 0.0:
                raise ValueError(
                    f"Edge {source_id} -> {edge.target_id} "
                    "must have a finite positive cost."
                )


def calculate_route_cost(
    graph: Mapping[int, Sequence[LaneletEdge]],
    route: Sequence[int],
) -> float:
    """Calculate the accumulated edge cost of a lanelet route."""
    route_ids = tuple(route)

    if len(route_ids) <= 1:
        return 0.0

    total_cost = 0.0

    for source_id, target_id in zip(
        route_ids,
        route_ids[1:],
    ):
        matching_edge = next(
            (
                edge
                for edge in graph[source_id]
                if edge.target_id == target_id
            ),
            None,
        )

        if matching_edge is None:
            raise ValueError(
                f"Route contains no graph edge from "
                f"{source_id} to {target_id}."
            )

        total_cost += matching_edge.cost

    return total_cost