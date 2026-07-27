"""Utilities for inspecting CommonRoad planning problems and lanelets."""

from dataclasses import dataclass

import numpy as np
from commonroad.planning.planning_problem import (
    PlanningProblem,
    PlanningProblemSet,
)
from commonroad.scenario.scenario import Scenario


@dataclass(frozen=True, slots=True)
class PlanningProblemSummary:
    """Important information extracted from one planning problem."""

    planning_problem_id: int
    initial_position: tuple[float, float]
    initial_velocity: float
    initial_orientation: float
    initial_time_step: int
    initial_lanelet_ids: tuple[int, ...]
    number_of_goal_states: int


@dataclass(frozen=True, slots=True)
class LaneletTopology:
    """Connectivity information of a single lanelet."""

    lanelet_id: int
    predecessor_ids: tuple[int, ...]
    successor_ids: tuple[int, ...]
    adjacent_left_id: int | None
    adjacent_left_same_direction: bool | None
    adjacent_right_id: int | None
    adjacent_right_same_direction: bool | None


def get_first_planning_problem(
    planning_problem_set: PlanningProblemSet,
) -> PlanningProblem:
    """Return the first planning problem in deterministic ID order.

    Raises:
        ValueError:
            If the planning-problem set is empty.
    """
    planning_problems = planning_problem_set.planning_problem_dict

    if not planning_problems:
        raise ValueError("The scenario contains no planning problems.")

    first_id = min(planning_problems)
    return planning_problems[first_id]


def summarize_planning_problem(
    scenario: Scenario,
    planning_problem: PlanningProblem,
) -> PlanningProblemSummary:
    """Extract the initial ego state and its matching lanelets."""
    initial_state = planning_problem.initial_state

    position = np.asarray(
        initial_state.position,
        dtype=float,
    ).reshape(-1)

    if position.size < 2:
        raise ValueError(
            "The initial position must contain at least x and y coordinates."
        )

    position_xy = position[:2]

    matching_lanelets = (
        scenario.lanelet_network.find_lanelet_by_position(
            [position_xy]
        )
    )

    initial_lanelet_ids = (
        tuple(int(lanelet_id) for lanelet_id in matching_lanelets[0])
        if matching_lanelets
        else ()
    )

    return PlanningProblemSummary(
        planning_problem_id=int(
            planning_problem.planning_problem_id
        ),
        initial_position=(
            float(position_xy[0]),
            float(position_xy[1]),
        ),
        initial_velocity=float(initial_state.velocity),
        initial_orientation=float(initial_state.orientation),
        initial_time_step=int(initial_state.time_step),
        initial_lanelet_ids=initial_lanelet_ids,
        number_of_goal_states=len(
            planning_problem.goal.state_list
        ),
    )


def extract_lanelet_topology(
    scenario: Scenario,
) -> dict[int, LaneletTopology]:
    """Extract predecessor, successor, and adjacency relations."""
    topology: dict[int, LaneletTopology] = {}

    lanelets = sorted(
        scenario.lanelet_network.lanelets,
        key=lambda lanelet: lanelet.lanelet_id,
    )

    for lanelet in lanelets:
        lanelet_id = int(lanelet.lanelet_id)

        topology[lanelet_id] = LaneletTopology(
            lanelet_id=lanelet_id,
            predecessor_ids=tuple(
                int(value) for value in lanelet.predecessor
            ),
            successor_ids=tuple(
                int(value) for value in lanelet.successor
            ),
            adjacent_left_id=(
                int(lanelet.adj_left)
                if lanelet.adj_left is not None
                else None
            ),
            adjacent_left_same_direction=(
                lanelet.adj_left_same_direction
            ),
            adjacent_right_id=(
                int(lanelet.adj_right)
                if lanelet.adj_right is not None
                else None
            ),
            adjacent_right_same_direction=(
                lanelet.adj_right_same_direction
            ),
        )

    return topology


def extract_goal_lanelet_ids(
    scenario: Scenario,
    planning_problem: PlanningProblem,
) -> tuple[int, ...]:
    """Extract all lanelet IDs intersecting the goal region.

    The function first uses lanelet IDs stored directly in the
    CommonRoad goal definition. It then additionally checks the
    geometric goal occupancy against the lanelet network.

    Raises:
        ValueError:
            If the goal region cannot be matched to any lanelet.
    """
    goal_lanelet_ids: set[int] = set()

    stored_goal_lanelets = (
        planning_problem.goal.lanelets_of_goal_position
    )

    if stored_goal_lanelets is not None:
        for lanelet_ids in stored_goal_lanelets.values():
            goal_lanelet_ids.update(
                int(lanelet_id)
                for lanelet_id in lanelet_ids
            )

    for goal_state in planning_problem.goal.state_list:
        goal_position = getattr(
            goal_state,
            "position",
            None,
        )

        if goal_position is None:
            continue

        matching_lanelets = (
            scenario.lanelet_network.find_lanelet_by_occupancy(
                goal_position
            )
        )

        goal_lanelet_ids.update(
            int(lanelet_id)
            for lanelet_id in matching_lanelets
        )

    if not goal_lanelet_ids:
        raise ValueError(
            "The goal region could not be matched to any lanelet."
        )

    return tuple(sorted(goal_lanelet_ids))