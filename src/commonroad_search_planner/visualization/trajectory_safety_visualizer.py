"""Visualization utilities for trajectory safety validation."""

from math import isinf
from pathlib import Path

import numpy as np
from commonroad.planning.planning_problem import (
    PlanningProblem,
)
from commonroad.scenario.scenario import Scenario
from commonroad.visualization.mp_renderer import MPRenderer
from matplotlib import pyplot as plt

from commonroad_search_planner.reference_path.geometry import (
    PathGeometry,
)
from commonroad_search_planner.safety.trajectory_validator import (
    TrajectorySafetyResult,
)


def save_trajectory_safety_overview(
    scenario: Scenario,
    planning_problem: PlanningProblem,
    path_geometry: PathGeometry,
    safety_result: TrajectorySafetyResult,
    output_path: str | Path,
) -> Path:
    """Save a map-based trajectory safety overview."""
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
        safety_result.positions[:, 0],
        safety_result.positions[:, 1],
        linewidth=3,
        color="purple",
        label="Simulated trajectory",
        zorder=40,
    )

    if safety_result.off_road_sample_count > 0:
        off_road_positions = safety_result.positions[~safety_result.on_road_mask]

        axis.scatter(
            off_road_positions[:, 0],
            off_road_positions[:, 1],
            s=45,
            marker="x",
            color="red",
            label="Off-road sample",
            zorder=45,
        )

    if safety_result.collision_sample_count > 0:
        collision_positions = safety_result.positions[safety_result.collision_mask]

        axis.scatter(
            collision_positions[:, 0],
            collision_positions[:, 1],
            s=55,
            marker="o",
            facecolors="none",
            edgecolors="black",
            linewidths=2,
            label="Approximate collision",
            zorder=46,
        )

    minimum_clearance = safety_result.minimum_obstacle_clearance

    minimum_clearance_text = (
        "no active obstacles" if isinf(minimum_clearance) else f"{minimum_clearance:.2f} m"
    )

    axis.set_title(
        "Trajectory Safety Validation\n"
        f"Off-road samples: "
        f"{safety_result.off_road_sample_count} | "
        f"Approximate collision samples: "
        f"{safety_result.collision_sample_count} | "
        f"Minimum clearance: "
        f"{minimum_clearance_text}",
        fontsize=13,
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


def save_obstacle_clearance_profile(
    safety_result: TrajectorySafetyResult,
    output_path: str | Path,
) -> Path:
    """Save nearest-obstacle clearance over simulation time."""
    destination = Path(output_path).expanduser().resolve()

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    finite_mask = np.isfinite(safety_result.obstacle_clearances)

    figure, axis = plt.subplots(figsize=(10, 5))

    axis.plot(
        safety_result.times[finite_mask],
        safety_result.obstacle_clearances[finite_mask],
        linewidth=2,
    )

    axis.axhline(
        0.0,
        linewidth=1.5,
        linestyle="--",
        label="Approximate contact threshold",
    )

    axis.set_title("Nearest-Obstacle Clearance")
    axis.set_xlabel("Time [s]")
    axis.set_ylabel("Bounding-circle clearance [m]")
    axis.grid(alpha=0.3)
    axis.legend()

    figure.tight_layout()

    figure.savefig(
        destination,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(figure)

    return destination
