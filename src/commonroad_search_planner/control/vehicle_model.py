"""Kinematic bicycle model for path-tracking simulation."""

from dataclasses import dataclass
from math import cos, pi, sin, tan

import numpy as np


@dataclass(frozen=True, slots=True)
class VehicleState:
    """State of a vehicle represented at its rear axle."""

    x: float
    y: float
    yaw: float
    speed: float

    @property
    def position(self) -> np.ndarray:
        """Return the two-dimensional vehicle position."""
        return np.array(
            [self.x, self.y],
            dtype=float,
        )


def normalize_angle(angle: float) -> float:
    """Normalize an angle to the interval [-pi, pi)."""
    return (float(angle) + pi) % (2.0 * pi) - pi


def update_kinematic_bicycle(
    state: VehicleState,
    *,
    acceleration: float,
    steering_angle: float,
    wheelbase: float,
    time_step: float,
    max_steering_angle: float,
    maximum_speed: float = 15.0,
) -> VehicleState:
    """Advance a vehicle using a kinematic bicycle model.

    Args:
        state:
            Current vehicle state.
        acceleration:
            Longitudinal acceleration in metres per second squared.
        steering_angle:
            Front-wheel steering angle in radians.
        wheelbase:
            Distance between front and rear axles in metres.
        time_step:
            Simulation step size in seconds.
        max_steering_angle:
            Absolute steering-angle limit in radians.
        maximum_speed:
            Maximum permitted vehicle speed.

    Returns:
        Updated vehicle state.
    """
    if wheelbase <= 0.0:
        raise ValueError("The vehicle wheelbase must be positive.")

    if time_step <= 0.0:
        raise ValueError("The simulation time step must be positive.")

    if max_steering_angle <= 0.0:
        raise ValueError("The maximum steering angle must be positive.")

    if maximum_speed <= 0.0:
        raise ValueError("The maximum speed must be positive.")

    limited_steering = float(
        np.clip(
            steering_angle,
            -max_steering_angle,
            max_steering_angle,
        )
    )

    new_x = state.x + state.speed * cos(state.yaw) * time_step

    new_y = state.y + state.speed * sin(state.yaw) * time_step

    yaw_rate = state.speed / wheelbase * tan(limited_steering)

    new_yaw = normalize_angle(state.yaw + yaw_rate * time_step)

    new_speed = float(
        np.clip(
            state.speed + acceleration * time_step,
            0.0,
            maximum_speed,
        )
    )

    return VehicleState(
        x=new_x,
        y=new_y,
        yaw=new_yaw,
        speed=new_speed,
    )
