"""Generate, smooth, and analyse an A* reference path."""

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
from commonroad_search_planner.reference_path.geometry import (
    build_path_geometry,
)
from commonroad_search_planner.search.a_star_search import (
    a_star_search,
)
from commonroad_search_planner.search.heuristics import (
    build_goal_distance_heuristic,
)
from commonroad_search_planner.visualization.path_geometry_visualizer import (
    save_curvature_profile,
    save_heading_profile,
    save_smoothed_path_visualization,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SCENARIO_PATH = (
    PROJECT_ROOT
    / "data"
    / "scenarios"
    / "USA_Peach-2_1_T-1.xml"
)

SMOOTHED_PATH_OUTPUT = (
    PROJECT_ROOT
    / "results"
    / "figures"
    / "astar_smoothed_reference_path.png"
)

HEADING_OUTPUT = (
    PROJECT_ROOT
    / "results"
    / "figures"
    / "astar_path_heading.png"
)

CURVATURE_OUTPUT = (
    PROJECT_ROOT
    / "results"
    / "figures"
    / "astar_path_curvature.png"
)


def main() -> None:
    """Run the complete reference-path geometry pipeline."""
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

    path_geometry = build_path_geometry(
        reference_path.points,
        smoothing_window=7,
        smoothing_iterations=3,
        spacing=1.0,
    )

    smoothed_path = save_smoothed_path_visualization(
        scenario,
        planning_problem,
        path_geometry,
        SMOOTHED_PATH_OUTPUT,
    )

    heading_path = save_heading_profile(
        path_geometry,
        HEADING_OUTPUT,
    )

    curvature_path = save_curvature_profile(
        path_geometry,
        CURVATURE_OUTPUT,
    )

    print("\nA* Reference Path Geometry")
    print("==========================")
    print(f"Scenario:          {scenario.scenario_id}")
    print(f"Lanelet route:     {astar_result.path}")
    print(
        f"Original points:   "
        f"{len(path_geometry.original_points)}"
    )
    print(
        f"Smoothed points:   "
        f"{len(path_geometry.smoothed_points)}"
    )
    print(
        f"Smoothed length:   "
        f"{path_geometry.length:.2f} m"
    )
    print(
        f"Start heading:     "
        f"{np.rad2deg(path_geometry.headings_rad[0]):.2f} deg"
    )
    print(
        f"End heading:       "
        f"{np.rad2deg(path_geometry.headings_rad[-1]):.2f} deg"
    )
    print(
        f"Maximum curvature: "
        f"{path_geometry.max_absolute_curvature:.4f} 1/m"
    )

    if np.isinf(
        path_geometry.minimum_turning_radius
    ):
        print(
            "Minimum radius:    infinite"
        )
    else:
        print(
            f"Minimum radius:    "
            f"{path_geometry.minimum_turning_radius:.2f} m"
        )

    print(f"Smoothed path:     {smoothed_path}")
    print(f"Heading profile:   {heading_path}")
    print(f"Curvature profile: {curvature_path}")


if __name__ == "__main__":
    main()