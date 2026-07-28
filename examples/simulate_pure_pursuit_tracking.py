"""Simulate Pure Pursuit tracking of an A* reference path."""

from pathlib import Path

import numpy as np

from commonroad_search_planner.control.pure_pursuit import (
    PurePursuitConfig,
)
from commonroad_search_planner.control.tracking_simulator import (
    TrackingSimulationConfig,
    simulate_path_tracking,
)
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
from commonroad_search_planner.visualization.vehicle_tracking_visualizer import (
    save_lateral_error_profile,
    save_speed_profile,
    save_steering_profile,
    save_tracking_overview,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SCENARIO_PATH = PROJECT_ROOT / "data" / "scenarios" / "USA_Peach-2_1_T-1.xml"

TRACKING_OUTPUT = PROJECT_ROOT / "results" / "figures" / "pure_pursuit_tracking.png"

ERROR_OUTPUT = PROJECT_ROOT / "results" / "figures" / "pure_pursuit_lateral_error.png"

SPEED_OUTPUT = PROJECT_ROOT / "results" / "figures" / "pure_pursuit_speed.png"

STEERING_OUTPUT = PROJECT_ROOT / "results" / "figures" / "pure_pursuit_steering.png"


def main() -> None:
    """Run the complete planning and tracking pipeline."""
    scenario, planning_problem_set = load_scenario(SCENARIO_PATH)

    planning_problem = get_first_planning_problem(planning_problem_set)

    planning_summary = summarize_planning_problem(
        scenario,
        planning_problem,
    )

    goal_lanelet_ids = extract_goal_lanelet_ids(
        scenario,
        planning_problem,
    )

    topology = extract_lanelet_topology(scenario)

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
        raise RuntimeError("A* could not find a route.")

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

    controller_config = PurePursuitConfig(
        wheelbase=2.7,
        base_lookahead_distance=3.0,
        speed_lookahead_gain=0.35,
        longitudinal_gain=1.2,
    )

    simulation_config = TrackingSimulationConfig(
        target_speed=3.0,
        time_step=0.1,
        maximum_time=60.0,
        goal_tolerance=1.0,
        slowdown_distance=10.0,
        maximum_speed=8.0,
    )

    tracking_result = simulate_path_tracking(
        path_geometry.smoothed_points,
        initial_yaw=float(path_geometry.headings_rad[0]),
        initial_speed=0.0,
        controller_config=controller_config,
        simulation_config=simulation_config,
    )

    tracking_path = save_tracking_overview(
        scenario,
        planning_problem,
        path_geometry,
        tracking_result,
        TRACKING_OUTPUT,
    )

    error_path = save_lateral_error_profile(
        tracking_result,
        ERROR_OUTPUT,
    )

    speed_path = save_speed_profile(
        tracking_result,
        SPEED_OUTPUT,
    )

    steering_path = save_steering_profile(
        tracking_result,
        STEERING_OUTPUT,
    )

    final_goal_distance = float(
        np.linalg.norm(tracking_result.positions[-1] - path_geometry.smoothed_points[-1])
    )

    print("\nPure Pursuit Tracking Simulation")
    print("================================")
    print(f"Scenario:          {scenario.scenario_id}")
    print(f"Reached goal:      {tracking_result.reached_goal}")
    print(f"Duration:          {tracking_result.duration:.2f} s")
    print(f"Mean error:        {tracking_result.mean_lateral_error:.3f} m")
    print(f"Maximum error:     {tracking_result.maximum_lateral_error:.3f} m")
    print(f"Final distance:    {final_goal_distance:.3f} m")
    print(f"Maximum speed:     {np.max(tracking_result.speeds):.3f} m/s")
    print(
        f"Maximum steering:  {np.max(np.abs(np.rad2deg(tracking_result.steering_angles))):.2f} deg"
    )
    print(f"Tracking figure:   {tracking_path}")
    print(f"Error profile:     {error_path}")
    print(f"Speed profile:     {speed_path}")
    print(f"Steering profile:  {steering_path}")


if __name__ == "__main__":
    main()
