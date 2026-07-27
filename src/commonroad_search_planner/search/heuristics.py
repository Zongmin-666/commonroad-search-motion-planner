"""Heuristic functions for informed lanelet route search."""

from math import isfinite

import numpy as np
from commonroad.scenario.scenario import Scenario


def build_goal_distance_heuristic(
    scenario: Scenario,
    goal_lanelet_ids: tuple[int, ...],
) -> dict[int, float]:
    """Calculate a goal-distance heuristic for every lanelet.

    For each non-goal lanelet, the heuristic is the Euclidean
    distance from the final centerline point of that lanelet to
    the closest centerline point belonging to any goal lanelet.

    Goal lanelets receive a heuristic value of zero.

    Args:
        scenario:
            Loaded CommonRoad scenario.
        goal_lanelet_ids:
            Lanelets which intersect the goal region.

    Returns:
        Dictionary mapping lanelet IDs to non-negative heuristic
        values.

    Raises:
        ValueError:
            If no goal lanelet is supplied or an ID is unknown.
    """
    if not goal_lanelet_ids:
        raise ValueError(
            "At least one goal lanelet is required."
        )

    lanelets_by_id = {
        int(lanelet.lanelet_id): lanelet
        for lanelet in scenario.lanelet_network.lanelets
    }

    goal_ids = set(goal_lanelet_ids)
    unknown_goal_ids = goal_ids - set(lanelets_by_id)

    if unknown_goal_ids:
        raise ValueError(
            "Unknown goal lanelet IDs: "
            f"{sorted(unknown_goal_ids)}"
        )

    goal_points = np.vstack(
        [
            np.asarray(
                lanelets_by_id[lanelet_id].center_vertices,
                dtype=float,
            )[:, :2]
            for lanelet_id in sorted(goal_ids)
        ]
    )

    heuristic_costs: dict[int, float] = {}

    for lanelet_id, lanelet in lanelets_by_id.items():
        if lanelet_id in goal_ids:
            heuristic_costs[lanelet_id] = 0.0
            continue

        lanelet_endpoint = np.asarray(
            lanelet.center_vertices[-1],
            dtype=float,
        )[:2]

        distances = np.linalg.norm(
            goal_points - lanelet_endpoint,
            axis=1,
        )

        heuristic_value = float(np.min(distances))

        if not isfinite(heuristic_value):
            raise ValueError(
                f"Lanelet {lanelet_id} has an invalid "
                "heuristic value."
            )

        heuristic_costs[lanelet_id] = heuristic_value

    return heuristic_costs