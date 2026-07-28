"""Tests for lightweight trajectory safety validation."""

from pathlib import Path

import numpy as np

from commonroad_search_planner.io.planning_problem_parser import (
    get_first_planning_problem,
)
from commonroad_search_planner.io.scenario_loader import (
    load_scenario,
)
from commonroad_search_planner.safety.trajectory_validator import (
    approximate_shape_radius,
    calculate_circular_clearance,
    evaluate_trajectory_safety,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SCENARIO_PATH = PROJECT_ROOT / "data" / "scenarios" / "USA_Peach-2_1_T-1.xml"


class RectangleLike:
    """Minimal rectangle-like object for radius testing."""

    length = 4.0
    width = 2.0


class CircleLike:
    """Minimal circle-like object for radius testing."""

    radius = 1.5


def test_rectangle_radius_uses_half_diagonal() -> None:
    """A rectangle should use its half diagonal as radius."""
    radius = approximate_shape_radius(RectangleLike())

    assert radius == np.hypot(2.0, 1.0)


def test_circle_radius_is_preserved() -> None:
    """A circular shape should retain its radius."""
    radius = approximate_shape_radius(CircleLike())

    assert radius == 1.5


def test_circular_clearance_is_positive_when_separated() -> None:
    """Separated circles should have positive clearance."""
    clearance = calculate_circular_clearance(
        np.array([0.0, 0.0]),
        1.0,
        np.array([5.0, 0.0]),
        1.5,
    )

    assert clearance == 2.5


def test_circular_clearance_is_negative_when_overlapping() -> None:
    """Overlapping circles should have negative clearance."""
    clearance = calculate_circular_clearance(
        np.array([0.0, 0.0]),
        2.0,
        np.array([3.0, 0.0]),
        2.0,
    )

    assert clearance == -1.0


def test_initial_position_is_on_commonroad_lanelet() -> None:
    """The planning problem initial position should be on-road."""
    scenario, planning_problem_set = load_scenario(SCENARIO_PATH)

    planning_problem = get_first_planning_problem(planning_problem_set)

    initial_position = np.asarray(
        planning_problem.initial_state.position,
        dtype=float,
    )

    result = evaluate_trajectory_safety(
        scenario,
        times=np.array([0.0]),
        positions=np.array([initial_position]),
    )

    assert result.on_road_mask[0]
