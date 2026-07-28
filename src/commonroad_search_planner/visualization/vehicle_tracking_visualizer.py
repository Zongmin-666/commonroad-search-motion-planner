"""Visualization utilities for vehicle path tracking."""

from pathlib import Path

import numpy as np
from commonroad.planning.planning_problem import (
    PlanningProblem,
)
from commonroad.scenario.scenario import Scenario
from commonroad.visualization.mp_renderer import MPRenderer
from matplotlib import pyplot as plt

from commonroad_search_planner.control.tracking_simulator import (
    TrackingResult,
)
from commonroad_search_planner.reference_path.geometry import (
    PathGeometry,
)


def save_tracking_overview(
    scenario: Scenario,
    planning_problem: PlanningProblem,
    path_geometry: PathGeometry,
    tracking_result: TrackingResult,
    output_path: str | Path,
) -> Path:
    """Save the path and simulated vehicle trajectory."""
    destination = Path(output_path).expanduser().resolve()

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    renderer = MPRenderer(figsize=(12, 14))

    scenario.draw(renderer)
    planning_problem.draw(renderer)
    renderer.render()

    axis = plt.gca()

    axis.plot(
        path_geometry.smoothed_points[:, 0],
        path_geometry.smoothed_points[:, 1],
        linewidth=4,
        color="orange",
        label="Reference path",
        zorder=35,
    )

    axis.plot(
        tracking_result.x_positions,
        tracking_result.y_positions,
        linewidth=3,
        color="purple",
        label="Simulated vehicle trajectory",
        zorder=40,
    )

    sample_step = max(
        1,
        len(tracking_result.times) // 25,
    )

    sampled_indices = np.arange(
        0,
        len(tracking_result.times),
        sample_step,
    )

    axis.quiver(
        tracking_result.x_positions[sampled_indices],
        tracking_result.y_positions[sampled_indices],
        np.cos(tracking_result.yaws[sampled_indices]),
        np.sin(tracking_result.yaws[sampled_indices]),
        color="purple",
        scale=25,
        width=0.004,
        zorder=41,
    )

    axis.scatter(
        tracking_result.x_positions[0],
        tracking_result.y_positions[0],
        s=80,
        color="green",
        label="Simulation start",
        zorder=42,
    )

    axis.scatter(
        tracking_result.x_positions[-1],
        tracking_result.y_positions[-1],
        s=90,
        color="red",
        marker="x",
        label="Simulation end",
        zorder=42,
    )

    goal_status = "reached" if tracking_result.reached_goal else "not reached"

    axis.set_title(
        "Pure Pursuit Path Tracking\n"
        f"Goal: {goal_status} | "
        f"Mean error: "
        f"{tracking_result.mean_lateral_error:.2f} m | "
        f"Maximum error: "
        f"{tracking_result.maximum_lateral_error:.2f} m",
        fontsize=14,
    )

    axis.set_aspect(
        "equal",
        adjustable="box",
    )

    axis.legend(loc="upper right")

    figure = plt.gcf()

    figure.savefig(
        destination,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(figure)

    return destination


def save_lateral_error_profile(
    result: TrackingResult,
    output_path: str | Path,
) -> Path:
    """Save lateral tracking error over time."""
    destination = Path(output_path).expanduser().resolve()

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    figure, axis = plt.subplots(figsize=(10, 5))

    axis.plot(
        result.times,
        result.lateral_errors,
        linewidth=2,
    )

    axis.set_title("Pure Pursuit Lateral Tracking Error")
    axis.set_xlabel("Time [s]")
    axis.set_ylabel("Point-to-path distance [m]")
    axis.grid(alpha=0.3)

    figure.tight_layout()

    figure.savefig(
        destination,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(figure)

    return destination


def save_speed_profile(
    result: TrackingResult,
    output_path: str | Path,
) -> Path:
    """Save vehicle speed over time."""
    destination = Path(output_path).expanduser().resolve()

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    figure, axis = plt.subplots(figsize=(10, 5))

    axis.plot(
        result.times,
        result.speeds,
        linewidth=2,
    )

    axis.set_title("Vehicle Speed Profile")
    axis.set_xlabel("Time [s]")
    axis.set_ylabel("Speed [m/s]")
    axis.grid(alpha=0.3)

    figure.tight_layout()

    figure.savefig(
        destination,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(figure)

    return destination


def save_steering_profile(
    result: TrackingResult,
    output_path: str | Path,
) -> Path:
    """Save steering angle over time."""
    destination = Path(output_path).expanduser().resolve()

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    figure, axis = plt.subplots(figsize=(10, 5))

    steering_degrees = np.rad2deg(result.steering_angles)

    axis.plot(
        result.times,
        steering_degrees,
        linewidth=2,
    )

    axis.axhline(
        0.0,
        linewidth=1,
        linestyle="--",
    )

    axis.set_title("Pure Pursuit Steering Profile")
    axis.set_xlabel("Time [s]")
    axis.set_ylabel("Steering angle [deg]")
    axis.grid(alpha=0.3)

    figure.tight_layout()

    figure.savefig(
        destination,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(figure)

    return destination
