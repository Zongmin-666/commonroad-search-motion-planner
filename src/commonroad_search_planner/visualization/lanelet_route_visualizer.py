"""Visualization utilities for lanelet-level routes."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from commonroad.planning.planning_problem import PlanningProblem
from commonroad.scenario.scenario import Scenario
from commonroad.visualization.mp_renderer import MPRenderer
from matplotlib import pyplot as plt


def save_lanelet_route_visualization(
    scenario: Scenario,
    planning_problem: PlanningProblem,
    route: Sequence[int],
    output_path: str | Path,
    *,
    algorithm_name: str = "Lanelet Route",
    route_color: str = "red",
) -> Path:
    """Draw a CommonRoad scenario and highlight a lanelet route.

    Args:
        scenario:
            Loaded CommonRoad scenario.
        planning_problem:
            Planning problem containing the initial state and goal.
        route:
            Ordered sequence of lanelet IDs.
        output_path:
            PNG file to which the visualization is written.
        algorithm_name:
            Name displayed in the figure title and legend.
        route_color:
            Matplotlib-compatible color used for the route.

    Returns:
        Absolute path of the generated image.

    Raises:
        ValueError:
            If the route is empty or contains an unknown lanelet.
    """
    route_ids = tuple(int(lanelet_id) for lanelet_id in route)

    if not route_ids:
        raise ValueError("The lanelet route must not be empty.")

    existing_lanelet_ids = {
        int(lanelet.lanelet_id)
        for lanelet in scenario.lanelet_network.lanelets
    }

    unknown_lanelets = set(route_ids) - existing_lanelet_ids

    if unknown_lanelets:
        raise ValueError(
            "The route contains unknown lanelets: "
            f"{sorted(unknown_lanelets)}"
        )

    destination = Path(output_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)

    renderer = MPRenderer(figsize=(12, 14))

    scenario.draw(renderer)
    planning_problem.draw(renderer)
    renderer.render()

    axis = plt.gca()

    for route_index, lanelet_id in enumerate(
        route_ids,
        start=1,
    ):
        lanelet = scenario.lanelet_network.find_lanelet_by_id(
            lanelet_id
        )

        center_vertices = np.asarray(
            lanelet.center_vertices,
            dtype=float,
        )

        axis.plot(
            center_vertices[:, 0],
            center_vertices[:, 1],
            linewidth=6,
            color=route_color,
            solid_capstyle="round",
            label=(
                f"{algorithm_name} route"
                if route_index == 1
                else None
            ),
            zorder=30,
        )

        midpoint = center_vertices[
            len(center_vertices) // 2
        ]

        vertical_offset = 7 if route_index % 2 else -16

        axis.annotate(
            str(route_index),
            xy=(midpoint[0], midpoint[1]),
            xytext=(6, vertical_offset),
            textcoords="offset points",
            fontsize=9,
            fontweight="bold",
            color=route_color,
            horizontalalignment="center",
            verticalalignment="center",
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": "white",
                "edgecolor": route_color,
                "alpha": 0.9,
            },
            zorder=31,
        )

    axis.set_title(
        f"{algorithm_name} Lanelet Route\n"
        f"Scenario: {scenario.scenario_id}",
        fontsize=16,
    )

    axis.set_aspect("equal", adjustable="box")
    axis.margins(0.05)
    axis.legend(loc="upper right")

    figure = plt.gcf()
    figure.savefig(
        destination,
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(figure)

    return destination