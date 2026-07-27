"""Compare BFS, UCS, and A* lanelet route search."""

from pathlib import Path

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


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SCENARIO_PATH = (
    PROJECT_ROOT
    / "data"
    / "scenarios"
    / "USA_Peach-2_1_T-1.xml"
)


def main() -> None:
    """Run and compare BFS, UCS, and A*."""
    scenario, planning_problem_set = load_scenario(
        SCENARIO_PATH
    )

    planning_problem = get_first_planning_problem(
        planning_problem_set
    )

    summary = summarize_planning_problem(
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
        start_ids=summary.initial_lanelet_ids,
        goal_ids=goal_lanelet_ids,
    )

    ucs_result = uniform_cost_search(
        graph=weighted_graph,
        start_ids=summary.initial_lanelet_ids,
        goal_ids=goal_lanelet_ids,
    )

    astar_result = a_star_search(
        graph=weighted_graph,
        start_ids=summary.initial_lanelet_ids,
        goal_ids=goal_lanelet_ids,
        heuristic_costs=heuristic_costs,
    )

    print("\nBFS, UCS, and A* Comparison")
    print("===========================")
    print(f"Scenario:       {scenario.scenario_id}")
    print(
        f"Start lanelets: {summary.initial_lanelet_ids}"
    )
    print(f"Goal lanelets:  {goal_lanelet_ids}")

    print("\nBreadth-First Search")
    print("--------------------")
    print(f"Route:           {bfs_result.path}")
    print(
        f"Expanded nodes:  {bfs_result.expanded_nodes}"
    )
    print(
        f"Visited nodes:   {bfs_result.visited_nodes}"
    )

    if bfs_result.path is not None:
        bfs_cost = calculate_route_cost(
            weighted_graph,
            bfs_result.path,
        )

        print(
            f"Lanelet count:   {len(bfs_result.path)}"
        )
        print(f"Weighted cost:   {bfs_cost:.2f}")

    print("\nUniform-Cost Search")
    print("-------------------")
    print(f"Route:           {ucs_result.path}")
    print(
        f"Expanded nodes:  {ucs_result.expanded_nodes}"
    )
    print(
        f"Visited nodes:   {ucs_result.visited_nodes}"
    )

    if ucs_result.path is not None:
        print(
            f"Lanelet count:   {len(ucs_result.path)}"
        )
        print(
            f"Weighted cost:   {ucs_result.total_cost:.2f}"
        )

    print("\nA* Search")
    print("--------")
    print(f"Route:           {astar_result.path}")
    print(
        f"Expanded nodes:  {astar_result.expanded_nodes}"
    )
    print(
        f"Visited nodes:   {astar_result.visited_nodes}"
    )

    if astar_result.path is not None:
        print(
            f"Lanelet count:   {len(astar_result.path)}"
        )
        print(
            f"Weighted cost:   {astar_result.total_cost:.2f}"
        )

    if (
        ucs_result.path is not None
        and astar_result.path is not None
    ):
        cost_difference = abs(
            ucs_result.total_cost
            - astar_result.total_cost
        )

        expanded_node_reduction = (
            ucs_result.expanded_nodes
            - astar_result.expanded_nodes
        )

        print("\nUCS and A* Validation")
        print("---------------------")
        print(
            "Cost difference: "
            f"{cost_difference:.6f}"
        )
        print(
            "Expanded-node reduction: "
            f"{expanded_node_reduction}"
        )
        print(
            "A positive reduction means A* expanded "
            "fewer nodes than UCS."
        )


if __name__ == "__main__":
    main()