"""Plan and visualize a lanelet-level route using BFS."""

import argparse
from pathlib import Path

from commonroad_search_planner.graph.lanelet_graph import (
    build_lanelet_graph,
    validate_lanelet_graph,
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
from commonroad_search_planner.search.breadth_first_search import (
    breadth_first_search,
)
from commonroad_search_planner.visualization.lanelet_route_visualizer import (
    save_lanelet_route_visualization,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_SCENARIO_PATH = (
    PROJECT_ROOT
    / "data"
    / "scenarios"
    / "USA_Peach-2_1_T-1.xml"
)

DEFAULT_OUTPUT_PATH = (
    PROJECT_ROOT
    / "results"
    / "figures"
    / "bfs_lanelet_route.png"
)


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description=(
            "Run breadth-first search on a CommonRoad "
            "lanelet graph."
        )
    )

    parser.add_argument(
        "--scenario",
        type=Path,
        default=DEFAULT_SCENARIO_PATH,
        help="Path to the CommonRoad XML scenario.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Path of the generated route visualization.",
    )

    parser.add_argument(
        "--successors-only",
        action="store_true",
        help=(
            "Use only successor connections and disable "
            "same-direction lane-change edges."
        ),
    )

    return parser.parse_args()


def main() -> None:
    """Run lanelet-level breadth-first search."""
    arguments = parse_arguments()

    scenario, planning_problem_set = load_scenario(
        arguments.scenario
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

    graph = build_lanelet_graph(
        topology,
        include_lane_changes=not arguments.successors_only,
    )

    validate_lanelet_graph(graph)

    result = breadth_first_search(
        graph=graph,
        start_ids=planning_summary.initial_lanelet_ids,
        goal_ids=goal_lanelet_ids,
    )

    print("\nLanelet-Level BFS")
    print("=================")
    print(f"Scenario:       {scenario.scenario_id}")
    print(
        f"Start lanelets: {planning_summary.initial_lanelet_ids}"
    )
    print(f"Goal lanelets:  {goal_lanelet_ids}")
    print(f"Graph nodes:    {len(graph)}")
    print(f"Expanded nodes: {result.expanded_nodes}")
    print(f"Visited nodes:  {result.visited_nodes}")

    if result.path is None:
        print("BFS route:      No reachable route found")
        return

    print(f"BFS route:      {result.path}")
    print(f"Route length:   {len(result.path)} lanelets")

    output_path = save_lanelet_route_visualization(
        scenario=scenario,
        planning_problem=planning_problem,
        route=result.path,
        output_path=arguments.output,
    )

    print(f"Visualization:  {output_path}")


if __name__ == "__main__":
    main()