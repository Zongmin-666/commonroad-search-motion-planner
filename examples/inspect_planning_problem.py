"""Inspect the planning problem and lanelet topology of a scenario."""

from pathlib import Path

from commonroad_search_planner.io.planning_problem_parser import (
    extract_lanelet_topology,
    get_first_planning_problem,
    summarize_planning_problem,
)
from commonroad_search_planner.io.scenario_loader import (
    load_scenario,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SCENARIO_PATH = (
    PROJECT_ROOT
    / "data"
    / "scenarios"
    / "ZAM_Tutorial-1_1_T-1.xml"
)


def main() -> None:
    """Print planning-problem and lanelet information."""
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

    topology = extract_lanelet_topology(scenario)

    print("\nPlanning Problem")
    print("================")
    print(
        f"Planning-problem ID: {summary.planning_problem_id}"
    )
    print(
        "Initial position:    "
        f"({summary.initial_position[0]:.2f}, "
        f"{summary.initial_position[1]:.2f})"
    )
    print(
        f"Initial velocity:    {summary.initial_velocity:.2f} m/s"
    )
    print(
        "Initial orientation: "
        f"{summary.initial_orientation:.4f} rad"
    )
    print(
        f"Initial time step:   {summary.initial_time_step}"
    )
    print(
        f"Initial lanelet IDs: {summary.initial_lanelet_ids}"
    )
    print(
        f"Number of goal states: {summary.number_of_goal_states}"
    )

    print("\nGoal Constraints")
    print("================")

    for index, goal_state in enumerate(
        planning_problem.goal.state_list,
        start=1,
    ):
        print(f"\nGoal state {index}")
        print(
            "  Position type: "
            f"{type(goal_state.position).__name__}"
        )
        print(
            "  Time-step constraint: "
            f"{getattr(goal_state, 'time_step', None)}"
        )
        print(
            "  Velocity constraint: "
            f"{getattr(goal_state, 'velocity', None)}"
        )
        print(
            "  Orientation constraint: "
            f"{getattr(goal_state, 'orientation', None)}"
        )

    print("\nLanelet Topology")
    print("================")

    for lanelet_id, lanelet in topology.items():
        print(f"\nLanelet {lanelet_id}")
        print(
            f"  Predecessors: {lanelet.predecessor_ids}"
        )
        print(
            f"  Successors:   {lanelet.successor_ids}"
        )
        print(
            "  Left adjacent: "
            f"{lanelet.adjacent_left_id} "
            f"(same direction: "
            f"{lanelet.adjacent_left_same_direction})"
        )
        print(
            "  Right adjacent: "
            f"{lanelet.adjacent_right_id} "
            f"(same direction: "
            f"{lanelet.adjacent_right_same_direction})"
        )


if __name__ == "__main__":
    main()