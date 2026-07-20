"""Load, inspect, and visualize a CommonRoad scenario."""

import argparse
from pathlib import Path

from matplotlib import pyplot as plt
from commonroad.visualization.mp_renderer import MPRenderer

from commonroad_search_planner.io.scenario_loader import (
    load_scenario,
    summarize_scenario,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_SCENARIO_PATH = (
    PROJECT_ROOT
    / "data"
    / "scenarios"
    / "ZAM_Tutorial-1_1_T-1.xml"
)

DEFAULT_OUTPUT_PATH = (
    PROJECT_ROOT
    / "results"
    / "figures"
    / "scenario_overview.png"
)


def parse_arguments() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Load and visualize a CommonRoad XML scenario."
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
        help="Path for the generated PNG image.",
    )

    return parser.parse_args()


def main() -> None:
    """Run the scenario loading and visualization example."""
    arguments = parse_arguments()

    scenario, planning_problem_set = load_scenario(
        arguments.scenario
    )
    summary = summarize_scenario(
        scenario,
        planning_problem_set,
    )

    print("\nCommonRoad scenario loaded successfully")
    print("---------------------------------------")
    print(f"Scenario ID:              {summary.scenario_id}")
    print(f"Time-step size:           {summary.time_step_size} s")
    print(f"Lanelets:                 {summary.number_of_lanelets}")
    print(
        "Dynamic obstacles:        "
        f"{summary.number_of_dynamic_obstacles}"
    )
    print(
        "Static obstacles:         "
        f"{summary.number_of_static_obstacles}"
    )
    print(
        "Planning problems:        "
        f"{summary.number_of_planning_problems}"
    )

    output_path = arguments.output.expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.switch_backend("Agg")
    figure = plt.figure(figsize=(14, 8))

    renderer = MPRenderer()
    scenario.draw(renderer)
    planning_problem_set.draw(renderer)
    renderer.render()

    figure.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(figure)

    print(f"\nVisualization saved to:\n{output_path}")


if __name__ == "__main__":
    main()
