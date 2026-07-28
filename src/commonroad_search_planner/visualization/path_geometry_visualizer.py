"""Visualization utilities for smoothed path geometry."""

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


def save_smoothed_path_visualization(
    scenario: Scenario,
    planning_problem: PlanningProblem,
    path_geometry: PathGeometry,
    output_path: str | Path,
) -> Path:
    """Draw the original and smoothed reference paths."""
    destination = Path(
        output_path
    ).expanduser().resolve()

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    renderer = MPRenderer(
        figsize=(12, 14)
    )

    scenario.draw(renderer)
    planning_problem.draw(renderer)
    renderer.render()

    axis = plt.gca()

    axis.plot(
        path_geometry.original_points[:, 0],
        path_geometry.original_points[:, 1],
        linestyle="--",
        linewidth=2,
        color="gray",
        alpha=0.8,
        label="Original reference path",
        zorder=35,
    )

    axis.plot(
        path_geometry.smoothed_points[:, 0],
        path_geometry.smoothed_points[:, 1],
        linewidth=4,
        color="orange",
        solid_capstyle="round",
        label="Smoothed reference path",
        zorder=40,
    )

    marker_step = max(
        1,
        len(path_geometry.smoothed_points) // 50,
    )

    axis.scatter(
        path_geometry.smoothed_points[
            ::marker_step,
            0,
        ],
        path_geometry.smoothed_points[
            ::marker_step,
            1,
        ],
        s=12,
        color="orange",
        zorder=41,
    )

    axis.scatter(
        path_geometry.smoothed_points[0, 0],
        path_geometry.smoothed_points[0, 1],
        s=70,
        color="green",
        marker="o",
        label="Path start",
        zorder=42,
    )

    axis.scatter(
        path_geometry.smoothed_points[-1, 0],
        path_geometry.smoothed_points[-1, 1],
        s=70,
        color="red",
        marker="x",
        label="Path end",
        zorder=42,
    )

    turning_radius = (
        path_geometry.minimum_turning_radius
    )

    turning_radius_text = (
        "infinite"
        if np.isinf(turning_radius)
        else f"{turning_radius:.2f} m"
    )

    axis.set_title(
        "Smoothed A* Reference Path\n"
        f"Length: {path_geometry.length:.2f} m | "
        f"Maximum |curvature|: "
        f"{path_geometry.max_absolute_curvature:.4f} 1/m | "
        f"Minimum radius: {turning_radius_text}",
        fontsize=13,
    )

    axis.set_aspect(
        "equal",
        adjustable="box",
    )

    axis.legend(
        loc="upper right"
    )

    figure = plt.gcf()

    figure.savefig(
        destination,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(figure)

    return destination


def save_heading_profile(
    path_geometry: PathGeometry,
    output_path: str | Path,
) -> Path:
    """Save heading angle over travelled distance."""
    destination = Path(
        output_path
    ).expanduser().resolve()

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    figure, axis = plt.subplots(
        figsize=(10, 5)
    )

    heading_degrees = np.rad2deg(
        path_geometry.headings_rad
    )

    axis.plot(
        path_geometry.cumulative_distances,
        heading_degrees,
        linewidth=2,
    )

    axis.set_title(
        "Reference Path Heading Profile"
    )
    axis.set_xlabel(
        "Distance along path [m]"
    )
    axis.set_ylabel(
        "Unwrapped heading [deg]"
    )
    axis.grid(
        alpha=0.3
    )

    figure.tight_layout()

    figure.savefig(
        destination,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(figure)

    return destination


def save_curvature_profile(
    path_geometry: PathGeometry,
    output_path: str | Path,
) -> Path:
    """Save curvature over travelled distance."""
    destination = Path(
        output_path
    ).expanduser().resolve()

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    figure, axis = plt.subplots(
        figsize=(10, 5)
    )

    axis.plot(
        path_geometry.cumulative_distances,
        path_geometry.curvature,
        linewidth=2,
    )

    axis.axhline(
        0.0,
        linewidth=1,
        linestyle="--",
    )

    axis.set_title(
        "Reference Path Curvature Profile"
    )
    axis.set_xlabel(
        "Distance along path [m]"
    )
    axis.set_ylabel(
        "Signed curvature [1/m]"
    )
    axis.grid(
        alpha=0.3
    )

    figure.tight_layout()

    figure.savefig(
        destination,
        dpi=200,
        bbox_inches="tight",
    )

    plt.close(figure)

    return destination