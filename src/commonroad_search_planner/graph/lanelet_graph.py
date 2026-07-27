"""Construction and validation of lanelet connectivity graphs."""

from collections.abc import Mapping
from typing import TypeAlias

from commonroad_search_planner.io.planning_problem_parser import (
    LaneletTopology,
)


LaneletGraph: TypeAlias = dict[int, tuple[int, ...]]


def build_lanelet_graph(
    topology: Mapping[int, LaneletTopology],
    *,
    include_lane_changes: bool = True,
) -> LaneletGraph:
    """Convert CommonRoad lanelet relations into a directed graph.

    Each lanelet ID becomes one graph node.

    Directed edges are created for:
    - successor lanelets;
    - left and right adjacent lanelets with the same driving direction,
      when lane changes are enabled.

    Args:
        topology:
            Lanelet connectivity information indexed by lanelet ID.
        include_lane_changes:
            Whether same-direction adjacent lanelets should be included.

    Returns:
        A directed adjacency dictionary.

    Raises:
        ValueError:
            If an edge references a lanelet which is not in the topology.
    """
    existing_ids = set(topology)
    graph: LaneletGraph = {}

    for lanelet_id in sorted(topology):
        lanelet = topology[lanelet_id]
        neighbors: set[int] = set(lanelet.successor_ids)

        if include_lane_changes:
            if (
                lanelet.adjacent_left_id is not None
                and lanelet.adjacent_left_same_direction is True
            ):
                neighbors.add(lanelet.adjacent_left_id)

            if (
                lanelet.adjacent_right_id is not None
                and lanelet.adjacent_right_same_direction is True
            ):
                neighbors.add(lanelet.adjacent_right_id)

        unknown_neighbors = neighbors - existing_ids

        if unknown_neighbors:
            raise ValueError(
                f"Lanelet {lanelet_id} references unknown "
                f"lanelets: {sorted(unknown_neighbors)}"
            )

        graph[lanelet_id] = tuple(sorted(neighbors))

    return graph


def validate_lanelet_graph(
    graph: Mapping[int, tuple[int, ...]],
) -> None:
    """Validate that all graph edges reference existing nodes.

    Raises:
        ValueError:
            If the graph is empty or contains an invalid edge.
    """
    if not graph:
        raise ValueError("The lanelet graph must not be empty.")

    node_ids = set(graph)

    for lanelet_id, neighbors in graph.items():
        unknown_neighbors = set(neighbors) - node_ids

        if unknown_neighbors:
            raise ValueError(
                f"Node {lanelet_id} contains unknown neighbors: "
                f"{sorted(unknown_neighbors)}"
            )