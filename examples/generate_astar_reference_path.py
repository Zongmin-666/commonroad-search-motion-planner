"""Generate a continuous reference path from an A* lanelet route."""

from pathlib import Path

import numpy as np

from commonroad_search_planner.graph.weighted_lanelet_graph import (
    build_weighted_lanelet_graph,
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
from commonroad_search_planner.reference_path.generator import (
    generate_reference_path,
)
from commonroad_search_planner.search.a_star_search import (
    a_star_search,
)
from commonroad_search_planner.search.heuristics import (
    build_goal_distance_heuristic,
)
from commonroad_search_planner.visualization.reference_path_visualizer import (
    save_reference_path_visualization,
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
    / "astar_reference_path.png"
)


def main() -> None:
    """Run A* and generate a continuous reference path."""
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

    topology = extract_lanelet_topology(
        scenario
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

    astar_result = a_star_search(
        graph=weighted_graph,
        start_ids=planning_summary.initial_lanelet_ids,
        goal_ids=goal_lanelet_ids,
        heuristic_costs=heuristic_costs,
    )

    if astar_result.path is None:
        raise RuntimeError(
            "A* could not find a lanelet route."
        )

    initial_position = np.asarray(
        planning_problem.initial_state.position,
        dtype=float,
    )

    reference_path = generate_reference_path(
        scenario,
        weighted_graph,
        astar_result.path,
        start_position=initial_position,
        spacing=1.0,
        lane_change_distance=12.0,
        lane_change_samples=20,
    )

    saved_path = save_reference_path_visualization(
        scenario,
        planning_problem,
        reference_path,
        OUTPUT_PATH,
    )

    print("\nA* Continuous Reference Path")
    print("============================")
    print(f"Scenario:       {scenario.scenario_id}")
    print(f"Lanelet route:  {astar_result.path}")
    print(
        f"Lanelet count:  {len(astar_result.path)}"
    )
    print(
        f"Raw points:     {len(reference_path.raw_points)}"
    )
    print(
        f"Resampled:      {len(reference_path.points)}"
    )
    print(
        f"Path length:    {reference_path.length:.2f} m"
    )
    print(
        f"First point:    {reference_path.points[0]}"
    )
    print(
        f"Last point:     {reference_path.points[-1]}"
    )
    print(f"Saved figure:   {saved_path}")


if __name__ == "__main__":
    main()