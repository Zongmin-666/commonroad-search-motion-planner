"""Visualize and compare BFS, UCS, and A* lanelet routes."""

from dataclasses import dataclass
from pathlib import Path

from matplotlib import pyplot as plt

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
from commonroad_search_planner.visualization.lanelet_route_visualizer import (
    save_lanelet_route_visualization,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SCENARIO_PATH = (
    PROJECT_ROOT
    / "data"
    / "scenarios"
    / "USA_Peach-2_1_T-1.xml"
)

OUTPUT_DIRECTORY = (
    PROJECT_ROOT
    / "results"
    / "figures"
)

COMPARISON_OUTPUT_PATH = (
    OUTPUT_DIRECTORY
    / "search_algorithm_comparison.png"
)


@dataclass(frozen=True, slots=True)
class RouteVisualization:
    """Information required to visualize one search result."""

    algorithm_name: str
    route: tuple[int, ...]
    total_cost: float
    expanded_nodes: int
    route_color: str
    output_path: Path


def save_comparison_figure(
    entries: tuple[RouteVisualization, ...],
) -> Path:
    """Combine individual route images into one comparison figure."""
    figure, axes = plt.subplots(
        nrows=1,
        ncols=len(entries),
        figsize=(24, 9),
    )

    for axis, entry in zip(axes, entries):
        image = plt.imread(entry.output_path)

        axis.imshow(image)
        axis.set_title(
            f"{entry.algorithm_name}\n"
            f"Cost: {entry.total_cost:.2f} | "
            f"Expanded nodes: {entry.expanded_nodes}",
            fontsize=14,
        )
        axis.axis("off")

    figure.suptitle(
        "Lanelet Route Search Comparison",
        fontsize=20,
        fontweight="bold",
    )

    figure.tight_layout()

    COMPARISON_OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    figure.savefig(
        COMPARISON_OUTPUT_PATH,
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(figure)

    return COMPARISON_OUTPUT_PATH.resolve()


def main() -> None:
    """Run all three algorithms and generate comparison images."""
    scenario, planning_problem_set = load_scenario(
        SCENARIO_PATH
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
        lane_change_penalty=15.0,
    )

    heuristic_costs = build_goal_distance_heuristic(
        scenario,
        goal_lanelet_ids,
    )

    bfs_result = breadth_first_search(
        graph=unweighted_graph,
        start_ids=planning_summary.initial_lanelet_ids,
        goal_ids=goal_lanelet_ids,
    )

    ucs_result = uniform_cost_search(
        graph=weighted_graph,
        start_ids=planning_summary.initial_lanelet_ids,
        goal_ids=goal_lanelet_ids,
    )

    astar_result = a_star_search(
        graph=weighted_graph,
        start_ids=planning_summary.initial_lanelet_ids,
        goal_ids=goal_lanelet_ids,
        heuristic_costs=heuristic_costs,
    )

    if bfs_result.path is None:
        raise RuntimeError("BFS failed to find a route.")

    if ucs_result.path is None:
        raise RuntimeError("UCS failed to find a route.")

    if astar_result.path is None:
        raise RuntimeError("A* failed to find a route.")

    bfs_cost = calculate_route_cost(
        weighted_graph,
        bfs_result.path,
    )

    entries = (
        RouteVisualization(
            algorithm_name="BFS",
            route=bfs_result.path,
            total_cost=bfs_cost,
            expanded_nodes=bfs_result.expanded_nodes,
            route_color="red",
            output_path=(
                OUTPUT_DIRECTORY
                / "bfs_route_comparison.png"
            ),
        ),
        RouteVisualization(
            algorithm_name="UCS",
            route=ucs_result.path,
            total_cost=ucs_result.total_cost,
            expanded_nodes=ucs_result.expanded_nodes,
            route_color="blue",
            output_path=(
                OUTPUT_DIRECTORY
                / "ucs_route_comparison.png"
            ),
        ),
        RouteVisualization(
            algorithm_name="A*",
            route=astar_result.path,
            total_cost=astar_result.total_cost,
            expanded_nodes=astar_result.expanded_nodes,
            route_color="green",
            output_path=(
                OUTPUT_DIRECTORY
                / "astar_route_comparison.png"
            ),
        ),
    )

    for entry in entries:
        saved_path = save_lanelet_route_visualization(
            scenario,
            planning_problem,
            entry.route,
            entry.output_path,
            algorithm_name=entry.algorithm_name,
            route_color=entry.route_color,
        )

        print(
            f"Saved {entry.algorithm_name} visualization: "
            f"{saved_path}"
        )

    comparison_path = save_comparison_figure(entries)

    print("\nSearch Visualization Summary")
    print("============================")

    for entry in entries:
        print(
            f"{entry.algorithm_name:<4} "
            f"cost={entry.total_cost:>6.2f}, "
            f"expanded={entry.expanded_nodes:>2}, "
            f"lanelets={len(entry.route):>2}"
        )

    print(
        "\nSaved comparison figure: "
        f"{comparison_path}"
    )


if __name__ == "__main__":
    main()