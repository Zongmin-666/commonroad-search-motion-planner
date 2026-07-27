"""A* search for weighted lanelet graphs."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from heapq import heappop, heappush
from math import inf, isfinite

from commonroad_search_planner.graph.weighted_lanelet_graph import (
    LaneletEdge,
)
from commonroad_search_planner.search.breadth_first_search import (
    reconstruct_path,
)


@dataclass(frozen=True, slots=True)
class AStarSearchResult:
    """Result returned by A* lanelet route search."""

    path: tuple[int, ...] | None
    total_cost: float
    expanded_nodes: int
    visited_nodes: int

    @property
    def route_found(self) -> bool:
        """Return whether a route was found."""
        return self.path is not None


def validate_heuristic_costs(
    graph: Mapping[int, Sequence[LaneletEdge]],
    heuristic_costs: Mapping[int, float],
    goal_ids: set[int],
) -> None:
    """Validate that all graph nodes have valid heuristic values."""
    graph_nodes = set(graph)
    missing_nodes = graph_nodes - set(heuristic_costs)

    if missing_nodes:
        raise ValueError(
            "Heuristic values are missing for lanelets: "
            f"{sorted(missing_nodes)}"
        )

    for lanelet_id in graph_nodes:
        heuristic_value = heuristic_costs[lanelet_id]

        if (
            not isfinite(heuristic_value)
            or heuristic_value < 0.0
        ):
            raise ValueError(
                f"Lanelet {lanelet_id} has an invalid "
                f"heuristic value: {heuristic_value}"
            )

    for goal_id in goal_ids:
        if abs(heuristic_costs[goal_id]) > 1e-9:
            raise ValueError(
                f"Goal lanelet {goal_id} must have "
                "a zero heuristic value."
            )


def a_star_search(
    graph: Mapping[int, Sequence[LaneletEdge]],
    start_ids: tuple[int, ...],
    goal_ids: tuple[int, ...],
    heuristic_costs: Mapping[int, float],
) -> AStarSearchResult:
    """Find a lowest-cost route using A* search.

    Args:
        graph:
            Directed weighted lanelet graph.
        start_ids:
            Lanelets containing the initial ego state.
        goal_ids:
            Lanelets intersecting the goal region.
        heuristic_costs:
            Estimated remaining cost for every lanelet.

    Returns:
        Search result containing the route, cost, and statistics.

    Raises:
        ValueError:
            If the graph, starts, goals, or heuristic are invalid.
    """
    if not graph:
        raise ValueError("The graph must not be empty.")

    if not start_ids:
        raise ValueError(
            "At least one start lanelet is required."
        )

    if not goal_ids:
        raise ValueError(
            "At least one goal lanelet is required."
        )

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

    validate_heuristic_costs(
        graph,
        heuristic_costs,
        valid_goal_ids,
    )

    priority_queue: list[tuple[float, float, int]] = []
    best_costs: dict[int, float] = {}
    parents: dict[int, int | None] = {}

    for start_id in valid_start_ids:
        best_costs[start_id] = 0.0
        parents[start_id] = None

        heappush(
            priority_queue,
            (
                heuristic_costs[start_id],
                0.0,
                start_id,
            ),
        )

    expanded_nodes = 0

    while priority_queue:
        (
            _estimated_total_cost,
            current_cost,
            current_id,
        ) = heappop(priority_queue)

        if current_cost > best_costs[current_id]:
            continue

        expanded_nodes += 1

        if current_id in valid_goal_ids:
            return AStarSearchResult(
                path=reconstruct_path(
                    parents,
                    current_id,
                ),
                total_cost=current_cost,
                expanded_nodes=expanded_nodes,
                visited_nodes=len(best_costs),
            )

        for edge in graph[current_id]:
            candidate_cost = current_cost + edge.cost

            if candidate_cost >= best_costs.get(
                edge.target_id,
                inf,
            ):
                continue

            best_costs[edge.target_id] = candidate_cost
            parents[edge.target_id] = current_id

            estimated_total_cost = (
                candidate_cost
                + heuristic_costs[edge.target_id]
            )

            heappush(
                priority_queue,
                (
                    estimated_total_cost,
                    candidate_cost,
                    edge.target_id,
                ),
            )

    return AStarSearchResult(
        path=None,
        total_cost=inf,
        expanded_nodes=expanded_nodes,
        visited_nodes=len(best_costs),
    )