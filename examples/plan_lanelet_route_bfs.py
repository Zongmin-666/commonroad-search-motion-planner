"""Plan and visualize a lanelet route using breadth-first search."""

from pathlib import Path

from commonroad_search_planner.graph.lanelet_graph import (
    build_lanelet_graph,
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

SCENARIO_PATH = (
    PROJECT_ROOT
    / "data"
    / "scenarios"
    / "USA_Peach-2_1_T-1.xml"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "results"
    / "figures"
    / "bfs_lanelet_route.png"
)


def main() -> None:
    """Run BFS and save the resulting lanelet route."""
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

    graph = build_lanelet_graph(
        topology,
        include_lane_changes=True,
    )

    result = breadth_first_search(
        graph=graph,
        start_ids=planning_summary.initial_lanelet_ids,
        goal_ids=goal_lanelet_ids,
    )

    if result.path is None:
        raise RuntimeError(
            "Breadth-first search could not find a route."
        )

    output_path = save_lanelet_route_visualization(
        scenario,
        planning_problem,
        result.path,
        OUTPUT_PATH,
        algorithm_name="Breadth-First Search",
        route_color="red",
    )

    print("\nBreadth-First Search Result")
    print("===========================")
    print(f"Scenario:         {scenario.scenario_id}")
    print(
        "Start lanelets:   "
        f"{planning_summary.initial_lanelet_ids}"
    )
    print(f"Goal lanelets:    {goal_lanelet_ids}")
    print(f"BFS route:        {result.path}")
    print(f"Lanelet count:    {len(result.path)}")
    print(f"Expanded nodes:   {result.expanded_nodes}")
    print(f"Visited nodes:    {result.visited_nodes}")
    print(f"Saved figure:     {output_path}")


if __name__ == "__main__":
    main()