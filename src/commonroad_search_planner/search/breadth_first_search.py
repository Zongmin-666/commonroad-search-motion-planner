"""Breadth-first search for lanelet-level route planning."""

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class BreadthFirstSearchResult:
    """Result returned by lanelet-level breadth-first search."""

    path: tuple[int, ...] | None
    expanded_nodes: int
    visited_nodes: int

    @property
    def route_found(self) -> bool:
        """Return whether a route was found."""
        return self.path is not None


def reconstruct_path(
    parents: Mapping[int, int | None],
    goal_id: int,
) -> tuple[int, ...]:
    """Reconstruct a path by following parent pointers."""
    reversed_path: list[int] = []
    current_id: int | None = goal_id

    while current_id is not None:
        reversed_path.append(current_id)
        current_id = parents[current_id]

    reversed_path.reverse()
    return tuple(reversed_path)


def breadth_first_search(
    graph: Mapping[int, tuple[int, ...]],
    start_ids: tuple[int, ...],
    goal_ids: tuple[int, ...],
) -> BreadthFirstSearchResult:
    """Find a lanelet route using breadth-first search.

    Multiple possible start and goal lanelets are supported.

    Args:
        graph:
            Directed lanelet adjacency dictionary.
        start_ids:
            Lanelets containing the initial ego state.
        goal_ids:
            Lanelets intersecting the goal region.

    Returns:
        Search result containing the path and search statistics.

    Raises:
        ValueError:
            If start or goal lanelets are missing from the graph.
    """
    if not graph:
        raise ValueError("The graph must not be empty.")

    if not start_ids:
        raise ValueError("At least one start lanelet is required.")

    if not goal_ids:
        raise ValueError("At least one goal lanelet is required.")

    graph_nodes = set(graph)
    valid_start_ids = tuple(
        sorted(set(start_ids) & graph_nodes)
    )
    valid_goal_ids = set(goal_ids) & graph_nodes

    if not valid_start_ids:
        raise ValueError(
            "None of the start lanelets exists in the graph."
        )

    if not valid_goal_ids:
        raise ValueError(
            "None of the goal lanelets exists in the graph."
        )

    queue: deque[int] = deque(valid_start_ids)

    parents: dict[int, int | None] = {
        start_id: None
        for start_id in valid_start_ids
    }

    expanded_nodes = 0

    while queue:
        current_id = queue.popleft()
        expanded_nodes += 1

        if current_id in valid_goal_ids:
            return BreadthFirstSearchResult(
                path=reconstruct_path(
                    parents,
                    current_id,
                ),
                expanded_nodes=expanded_nodes,
                visited_nodes=len(parents),
            )

        for neighbor_id in graph[current_id]:
            if neighbor_id in parents:
                continue

            parents[neighbor_id] = current_id
            queue.append(neighbor_id)

    return BreadthFirstSearchResult(
        path=None,
        expanded_nodes=expanded_nodes,
        visited_nodes=len(parents),
    )