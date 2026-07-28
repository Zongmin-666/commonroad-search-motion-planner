"""Tests for the vehicle model and path tracking."""

from math import radians

import numpy as np

from commonroad_search_planner.control.pure_pursuit import (
    PurePursuitConfig,
    calculate_pure_pursuit_command,
)
from commonroad_search_planner.control.tracking_simulator import (
    TrackingSimulationConfig,
    simulate_path_tracking,
)
from commonroad_search_planner.control.vehicle_model import (
    VehicleState,
    update_kinematic_bicycle,
)


def test_bicycle_model_moves_straight() -> None:
    """Zero steering should move the vehicle straight."""
    state = VehicleState(
        x=0.0,
        y=0.0,
        yaw=0.0,
        speed=2.0,
    )

    updated_state = update_kinematic_bicycle(
        state,
        acceleration=0.0,
        steering_angle=0.0,
        wheelbase=2.7,
        time_step=1.0,
        max_steering_angle=radians(35.0),
    )

    assert updated_state.x == 2.0
    assert updated_state.y == 0.0
    assert updated_state.yaw == 0.0


def test_positive_steering_changes_heading() -> None:
    """Positive steering should increase vehicle heading."""
    state = VehicleState(
        x=0.0,
        y=0.0,
        yaw=0.0,
        speed=3.0,
    )

    updated_state = update_kinematic_bicycle(
        state,
        acceleration=0.0,
        steering_angle=radians(10.0),
        wheelbase=2.7,
        time_step=0.1,
        max_steering_angle=radians(35.0),
    )

    assert updated_state.yaw > 0.0


def test_pure_pursuit_straight_path_has_small_steering() -> None:
    """A vehicle aligned with a straight path needs little steering."""
    path = np.column_stack(
        (
            np.linspace(0.0, 20.0, 101),
            np.zeros(101),
        )
    )

    state = VehicleState(
        x=0.0,
        y=0.0,
        yaw=0.0,
        speed=2.0,
    )

    command = calculate_pure_pursuit_command(
        path,
        state,
        target_speed=3.0,
        previous_target_index=0,
        config=PurePursuitConfig(),
    )

    assert abs(command.steering_angle) < 1e-8
    assert command.target_index > 0


def test_tracking_reaches_end_of_straight_path() -> None:
    """Pure Pursuit should track a simple straight path."""
    path = np.column_stack(
        (
            np.linspace(0.0, 20.0, 101),
            np.zeros(101),
        )
    )

    result = simulate_path_tracking(
        path,
        controller_config=PurePursuitConfig(
            base_lookahead_distance=2.0,
        ),
        simulation_config=TrackingSimulationConfig(
            target_speed=2.0,
            maximum_time=20.0,
            goal_tolerance=1.0,
        ),
    )

    assert result.reached_goal
    assert result.maximum_lateral_error < 0.1
