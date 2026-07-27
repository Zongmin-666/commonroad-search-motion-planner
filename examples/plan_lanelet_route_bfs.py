"""Plan a lanelet-level route using breadth-first search."""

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


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SCENARIO_PATH = (
    PROJECT_ROOT
    / "data"
    / "scenarios"
    / "ZAM_Tutorial-1_1_T-1.xml"
)


def main() -> None:
    """Load a scenario and run lanelet-level BFS."""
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

    validate_lanelet_graph(graph)

    result = breadth_first_search(
        graph,
        start_ids=planning_summary.initial_lanelet_ids,
        goal_ids=goal_lanelet_ids,
    )

    print("\nLanelet-Level BFS")
    print("=================")
    print(
        f"Start lanelets: {planning_summary.initial_lanelet_ids}"
    )
    print(f"Goal lanelets:  {goal_lanelet_ids}")
    print(f"Graph nodes:    {len(graph)}")
    print(f"Expanded nodes: {result.expanded_nodes}")
    print(f"Visited nodes:  {result.visited_nodes}")

    if result.route_found:
        print(f"BFS route:      {result.path}")
        print(
            f"Route length:   {len(result.path or ())} lanelets"
        )
    else:
        print("BFS route:      No reachable route found")


if __name__ == "__main__":
    main()