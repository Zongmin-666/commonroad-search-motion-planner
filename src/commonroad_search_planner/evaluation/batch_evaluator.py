"""Batch evaluation utilities for lanelet route-search algorithms."""

import csv
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from commonroad_search_planner.graph.lanelet_graph import (
    build_lanelet_graph,
)
from commonroad_search_planner.graph.weighted_lanelet_graph import (
    build_weighted_lanelet_graph,
    calculate_route_cost,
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
from commonroad_search_planner.search.a_star_search import (
    a_star_search,
)
from commonroad_search_planner.search.breadth_first_search import (
    breadth_first_search,
)
from commonroad_search_planner.search.heuristics import (
    build_goal_distance_heuristic,
)
from commonroad_search_planner.search.uniform_cost_search import (
    uniform_cost_search,
)


@dataclass(frozen=True, slots=True)
class SearchEvaluation:
    """Evaluation result for one algorithm on one scenario."""

    scenario_id: str
    scenario_file: str
    algorithm: str
    route_found: bool
    lanelet_count: int
    weighted_cost: float | None
    expanded_nodes: int
    visited_nodes: int
    runtime_ms: float


def evaluate_scenario(
    scenario_path: str | Path,
    *,
    lane_change_penalty: float = 15.0,
) -> tuple[SearchEvaluation, ...]:
    """Evaluate BFS, UCS, and A* on one CommonRoad scenario.

    The reported runtime only measures the search algorithm itself.
    Scenario loading and graph construction are not included.

    Args:
        scenario_path:
            Path to a CommonRoad XML scenario.
        lane_change_penalty:
            Additional weighted cost assigned to lane changes.

    Returns:
        Three evaluation rows in the order BFS, UCS, and A*.
    """
    resolved_path = Path(scenario_path).expanduser().resolve()

    scenario, planning_problem_set = load_scenario(
        resolved_path
    )

    planning_problem = get_first_planning_problem(
        planning_problem_set
    )

    planning_summary = summarize_planning_problem(
        scenario,
        planning_problem,
    )

    goal_lanelet_ids = extract_goal_lanelet_ids(
        scenario,
        planning_problem,
    )

    topology = extract_lanelet_topology(scenario)

    unweighted_graph = build_lanelet_graph(
        topology,
        include_lane_changes=True,
    )

    weighted_graph = build_weighted_lanelet_graph(
        scenario,
        topology,
        include_lane_changes=True,
        lane_change_penalty=lane_change_penalty,
    )

    heuristic_costs = build_goal_distance_heuristic(
        scenario,
        goal_lanelet_ids,
    )

    start_ids = planning_summary.initial_lanelet_ids

    bfs_start_time = perf_counter()

    bfs_result = breadth_first_search(
        graph=unweighted_graph,
        start_ids=start_ids,
        goal_ids=goal_lanelet_ids,
    )

    bfs_runtime_ms = (
        perf_counter() - bfs_start_time
    ) * 1000.0

    ucs_start_time = perf_counter()

    ucs_result = uniform_cost_search(
        graph=weighted_graph,
        start_ids=start_ids,
        goal_ids=goal_lanelet_ids,
    )

    ucs_runtime_ms = (
        perf_counter() - ucs_start_time
    ) * 1000.0

    astar_start_time = perf_counter()

    astar_result = a_star_search(
        graph=weighted_graph,
        start_ids=start_ids,
        goal_ids=goal_lanelet_ids,
        heuristic_costs=heuristic_costs,
    )

    astar_runtime_ms = (
        perf_counter() - astar_start_time
    ) * 1000.0

    bfs_cost = None

    if bfs_result.path is not None:
        bfs_cost = calculate_route_cost(
            weighted_graph,
            bfs_result.path,
        )

    scenario_id = str(scenario.scenario_id)

    return (
        SearchEvaluation(
            scenario_id=scenario_id,
            scenario_file=resolved_path.name,
            algorithm="BFS",
            route_found=bfs_result.route_found,
            lanelet_count=(
                len(bfs_result.path)
                if bfs_result.path is not None
                else 0
            ),
            weighted_cost=bfs_cost,
            expanded_nodes=bfs_result.expanded_nodes,
            visited_nodes=bfs_result.visited_nodes,
            runtime_ms=bfs_runtime_ms,
        ),
        SearchEvaluation(
            scenario_id=scenario_id,
            scenario_file=resolved_path.name,
            algorithm="UCS",
            route_found=ucs_result.route_found,
            lanelet_count=(
                len(ucs_result.path)
                if ucs_result.path is not None
                else 0
            ),
            weighted_cost=(
                ucs_result.total_cost
                if ucs_result.route_found
                else None
            ),
            expanded_nodes=ucs_result.expanded_nodes,
            visited_nodes=ucs_result.visited_nodes,
            runtime_ms=ucs_runtime_ms,
        ),
        SearchEvaluation(
            scenario_id=scenario_id,
            scenario_file=resolved_path.name,
            algorithm="A*",
            route_found=astar_result.route_found,
            lanelet_count=(
                len(astar_result.path)
                if astar_result.path is not None
                else 0
            ),
            weighted_cost=(
                astar_result.total_cost
                if astar_result.route_found
                else None
            ),
            expanded_nodes=astar_result.expanded_nodes,
            visited_nodes=astar_result.visited_nodes,
            runtime_ms=astar_runtime_ms,
        ),
    )


def evaluate_scenario_directory(
    scenario_directory: str | Path,
    *,
    lane_change_penalty: float = 15.0,
) -> tuple[SearchEvaluation, ...]:
    """Evaluate all XML scenarios inside one directory."""
    directory = Path(
        scenario_directory
    ).expanduser().resolve()

    scenario_paths = tuple(
        sorted(directory.glob("*.xml"))
    )

    if not scenario_paths:
        raise FileNotFoundError(
            f"No XML scenarios were found in {directory}."
        )

    evaluations: list[SearchEvaluation] = []

    for scenario_path in scenario_paths:
        evaluations.extend(
            evaluate_scenario(
                scenario_path,
                lane_change_penalty=lane_change_penalty,
            )
        )

    return tuple(evaluations)


def write_evaluation_csv(
    evaluations: Sequence[SearchEvaluation],
    output_path: str | Path,
) -> Path:
    """Write search evaluation rows to a CSV file."""
    if not evaluations:
        raise ValueError(
            "At least one evaluation row is required."
        )

    destination = Path(output_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = (
        "scenario_id",
        "scenario_file",
        "algorithm",
        "route_found",
        "lanelet_count",
        "weighted_cost",
        "expanded_nodes",
        "visited_nodes",
        "runtime_ms",
    )

    with destination.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

        for evaluation in evaluations:
            writer.writerow(
                {
                    "scenario_id": evaluation.scenario_id,
                    "scenario_file": evaluation.scenario_file,
                    "algorithm": evaluation.algorithm,
                    "route_found": evaluation.route_found,
                    "lanelet_count": evaluation.lanelet_count,
                    "weighted_cost": (
                        ""
                        if evaluation.weighted_cost is None
                        else (
                            f"{evaluation.weighted_cost:.6f}"
                        )
                    ),
                    "expanded_nodes": (
                        evaluation.expanded_nodes
                    ),
                    "visited_nodes": (
                        evaluation.visited_nodes
                    ),
                    "runtime_ms": (
                        f"{evaluation.runtime_ms:.6f}"
                    ),
                }
            )

    return destination