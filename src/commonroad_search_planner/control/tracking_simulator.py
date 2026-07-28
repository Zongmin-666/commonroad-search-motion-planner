"""Simulation of Pure Pursuit reference-path tracking."""

from dataclasses import dataclass
from math import atan2

import numpy as np

from commonroad_search_planner.control.pure_pursuit import (
    PurePursuitConfig,
    calculate_pure_pursuit_command,
)
from commonroad_search_planner.control.vehicle_model import (
    VehicleState,
    update_kinematic_bicycle,
)


@dataclass(frozen=True, slots=True)
class TrackingSimulationConfig:
    """Configuration of a path-tracking simulation."""

    target_speed: float = 3.0
    time_step: float = 0.1
    maximum_time: float = 60.0
    goal_tolerance: float = 1.0
    slowdown_distance: float = 10.0
    maximum_speed: float = 8.0

    def __post_init__(self) -> None:
        """Validate simulation parameters."""
        if self.target_speed <= 0.0:
            raise ValueError("The target speed must be positive.")

        if self.time_step <= 0.0:
            raise ValueError("The simulation time step must be positive.")

        if self.maximum_time <= 0.0:
            raise ValueError("The maximum simulation time must be positive.")

        if self.goal_tolerance <= 0.0:
            raise ValueError("The goal tolerance must be positive.")

        if self.slowdown_distance <= 0.0:
            raise ValueError("The slowdown distance must be positive.")


@dataclass(frozen=True, slots=True)
class TrackingResult:
    """Recorded result of one path-tracking simulation."""

    times: np.ndarray
    x_positions: np.ndarray
    y_positions: np.ndarray
    yaws: np.ndarray
    speeds: np.ndarray
    steering_angles: np.ndarray
    accelerations: np.ndarray
    target_indices: np.ndarray
    lateral_errors: np.ndarray
    reached_goal: bool

    @property
    def duration(self) -> float:
        """Return the simulation duration."""
        return float(self.times[-1])

    @property
    def positions(self) -> np.ndarray:
        """Return all simulated vehicle positions."""
        return np.column_stack(
            (
                self.x_positions,
                self.y_positions,
            )
        )

    @property
    def mean_lateral_error(self) -> float:
        """Return mean point-to-path distance."""
        return float(np.mean(self.lateral_errors))

    @property
    def maximum_lateral_error(self) -> float:
        """Return maximum point-to-path distance."""
        return float(np.max(self.lateral_errors))


def calculate_lateral_error(
    path_points: np.ndarray,
    position: np.ndarray,
) -> float:
    """Calculate the minimum point-to-path-point distance."""
    points = np.asarray(
        path_points,
        dtype=float,
    )[:, :2]

    vehicle_position = np.asarray(
        position,
        dtype=float,
    ).reshape(-1)[:2]

    distances = np.linalg.norm(
        points - vehicle_position,
        axis=1,
    )

    return float(np.min(distances))


def _calculate_initial_yaw(
    path_points: np.ndarray,
) -> float:
    """Calculate initial heading from the first path segment."""
    direction = path_points[1] - path_points[0]

    return atan2(
        direction[1],
        direction[0],
    )


def simulate_path_tracking(
    path_points: np.ndarray,
    *,
    initial_yaw: float | None = None,
    initial_speed: float = 0.0,
    controller_config: PurePursuitConfig | None = None,
    simulation_config: TrackingSimulationConfig | None = None,
) -> TrackingResult:
    """Simulate a vehicle following a reference path."""
    points = np.asarray(
        path_points,
        dtype=float,
    )

    if points.ndim != 2 or points.shape[1] < 2 or len(points) < 2:
        raise ValueError("At least two path points are required.")

    points = points[:, :2]

    if not np.isfinite(points).all():
        raise ValueError("The path contains invalid coordinates.")

    if initial_speed < 0.0:
        raise ValueError("The initial speed must not be negative.")

    controller = controller_config if controller_config is not None else PurePursuitConfig()

    simulation = simulation_config if simulation_config is not None else TrackingSimulationConfig()

    starting_yaw = _calculate_initial_yaw(points) if initial_yaw is None else float(initial_yaw)

    initial_state = VehicleState(
        x=float(points[0, 0]),
        y=float(points[0, 1]),
        yaw=starting_yaw,
        speed=float(initial_speed),
    )

    states = [initial_state]
    times = [0.0]
    steering_angles = [0.0]
    accelerations = [0.0]
    target_indices = [0]
    lateral_errors = [0.0]

    previous_target_index = 0
    reached_goal = False

    maximum_steps = int(simulation.maximum_time / simulation.time_step)

    goal_position = points[-1]

    for step in range(maximum_steps):
        current_state = states[-1]

        goal_distance = float(np.linalg.norm(current_state.position - goal_position))

        if goal_distance <= simulation.goal_tolerance and previous_target_index >= len(points) - 1:
            reached_goal = True
            break

        desired_speed = simulation.target_speed

        if goal_distance < simulation.slowdown_distance:
            slowdown_ratio = goal_distance / simulation.slowdown_distance

            desired_speed = max(
                0.5,
                simulation.target_speed * slowdown_ratio,
            )

        command = calculate_pure_pursuit_command(
            points,
            current_state,
            target_speed=desired_speed,
            previous_target_index=(previous_target_index),
            config=controller,
        )

        previous_target_index = max(
            previous_target_index,
            command.target_index,
        )

        new_state = update_kinematic_bicycle(
            current_state,
            acceleration=command.acceleration,
            steering_angle=command.steering_angle,
            wheelbase=controller.wheelbase,
            time_step=simulation.time_step,
            max_steering_angle=(controller.max_steering_angle),
            maximum_speed=simulation.maximum_speed,
        )

        states.append(new_state)

        times.append((step + 1) * simulation.time_step)

        steering_angles.append(command.steering_angle)

        accelerations.append(command.acceleration)

        target_indices.append(previous_target_index)

        lateral_errors.append(
            calculate_lateral_error(
                points,
                new_state.position,
            )
        )

    state_array = np.array(
        [
            (
                state.x,
                state.y,
                state.yaw,
                state.speed,
            )
            for state in states
        ],
        dtype=float,
    )

    return TrackingResult(
        times=np.asarray(times),
        x_positions=state_array[:, 0],
        y_positions=state_array[:, 1],
        yaws=state_array[:, 2],
        speeds=state_array[:, 3],
        steering_angles=np.asarray(steering_angles),
        accelerations=np.asarray(accelerations),
        target_indices=np.asarray(
            target_indices,
            dtype=int,
        ),
        lateral_errors=np.asarray(lateral_errors),
        reached_goal=reached_goal,
    )
