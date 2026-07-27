"""Visualization utilities for lanelet-level routes."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt
from commonroad.planning.planning_problem import PlanningProblem
from commonroad.scenario.scenario import Scenario
from commonroad.visualization.mp_renderer import MPRenderer


def save_lanelet_route_visualization(
    scenario: Scenario,
    planning_problem: PlanningProblem,
    route: Sequence[int],
    output_path: str | Path,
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

    renderer = MPRenderer(figsize=(14, 10))

    scenario.draw(renderer)
    planning_problem.draw(renderer)
    renderer.render()

    axis = plt.gca()

    for route_index, lanelet_id in enumerate(route_ids, start=1):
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
            linewidth=4,
        )

        midpoint = center_vertices[
            len(center_vertices) // 2
        ]

        axis.annotate(
            f"{route_index}: {lanelet_id}",
            xy=(midpoint[0], midpoint[1]),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=8,
        )

    initial_position = np.asarray(
        planning_problem.initial_state.position,
        dtype=float,
    ).reshape(-1)

    axis.scatter(
        initial_position[0],
        initial_position[1],
        s=80,
        marker="o",
        label="Initial state",
        zorder=10,
    )

    axis.set_title(
        "Breadth-First Search Lanelet Route\n"
        f"Scenario: {scenario.scenario_id}"
    )
    axis.set_aspect("equal", adjustable="box")
    axis.legend()
    axis.margins(0.05)

    figure = plt.gcf()
    figure.savefig(
        destination,
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(figure)

    return destination