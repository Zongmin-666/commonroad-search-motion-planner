"""Visualization utilities for continuous reference paths."""

from pathlib import Path

from commonroad.planning.planning_problem import (
    PlanningProblem,
)
from commonroad.scenario.scenario import Scenario
from commonroad.visualization.mp_renderer import MPRenderer
from matplotlib import pyplot as plt

from commonroad_search_planner.reference_path.generator import (
    ReferencePath,
)


def save_reference_path_visualization(
    scenario: Scenario,
    planning_problem: PlanningProblem,
    reference_path: ReferencePath,
    output_path: str | Path,
) -> Path:
    """Draw and save a continuous reference path."""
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
        reference_path.raw_points[:, 0],
        reference_path.raw_points[:, 1],
        linestyle="--",
        linewidth=2,
        color="black",
        alpha=0.5,
        label="Raw route geometry",
        zorder=35,
    )

    axis.plot(
        reference_path.points[:, 0],
        reference_path.points[:, 1],
        linewidth=4,
        color="orange",
        solid_capstyle="round",
        label="A* reference path",
        zorder=40,
    )

    marker_step = max(
        1,
        len(reference_path.points) // 50,
    )

    axis.scatter(
        reference_path.points[::marker_step, 0],
        reference_path.points[::marker_step, 1],
        s=12,
        color="orange",
        zorder=41,
    )

    axis.set_title(
        "Continuous A* Reference Path\n"
        f"Length: {reference_path.length:.2f} m | "
        f"Points: {len(reference_path.points)}",
        fontsize=15,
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