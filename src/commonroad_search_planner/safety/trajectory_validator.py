"""Lightweight safety validation for simulated trajectories."""

from dataclasses import dataclass
from math import hypot, inf

import numpy as np
from commonroad.scenario.scenario import Scenario


@dataclass(frozen=True, slots=True)
class TrajectorySafetyResult:
    """Safety-validation result for one simulated trajectory."""

    times: np.ndarray
    positions: np.ndarray
    on_road_mask: np.ndarray
    collision_mask: np.ndarray
    obstacle_clearances: np.ndarray
    nearest_obstacle_ids: np.ndarray

    @property
    def off_road_indices(self) -> tuple[int, ...]:
        """Return indices at which the vehicle center is off-road."""
        return tuple(int(index) for index in np.flatnonzero(~self.on_road_mask))

    @property
    def collision_indices(self) -> tuple[int, ...]:
        """Return indices with an approximate obstacle overlap."""
        return tuple(int(index) for index in np.flatnonzero(self.collision_mask))

    @property
    def off_road_sample_count(self) -> int:
        """Return the number of off-road samples."""
        return int(np.count_nonzero(~self.on_road_mask))

    @property
    def collision_sample_count(self) -> int:
        """Return the number of approximate collision samples."""
        return int(np.count_nonzero(self.collision_mask))

    @property
    def minimum_obstacle_clearance(self) -> float:
        """Return the minimum finite obstacle clearance."""
        finite_clearances = self.obstacle_clearances[np.isfinite(self.obstacle_clearances)]

        if len(finite_clearances) == 0:
            return inf

        return float(np.min(finite_clearances))

    @property
    def trajectory_is_on_road(self) -> bool:
        """Return whether all vehicle-center samples are on-road."""
        return bool(np.all(self.on_road_mask))

    @property
    def collision_free(self) -> bool:
        """Return whether no approximate overlap was detected."""
        return not bool(np.any(self.collision_mask))


def approximate_shape_radius(shape: object) -> float:
    """Approximate a CommonRoad shape with a bounding-circle radius.

    Rectangle shapes use their half diagonal. Circle shapes use
    their radius. Polygon-like shapes use the maximum distance
    between their center and a vertex.
    """
    radius = getattr(shape, "radius", None)

    if radius is not None:
        radius_value = float(radius)

        if radius_value > 0.0:
            return radius_value

    length = getattr(shape, "length", None)
    width = getattr(shape, "width", None)

    if length is not None and width is not None:
        length_value = float(length)
        width_value = float(width)

        if length_value > 0.0 and width_value > 0.0:
            return hypot(
                length_value / 2.0,
                width_value / 2.0,
            )

    vertices = getattr(shape, "vertices", None)

    if vertices is not None:
        vertex_array = np.asarray(vertices, dtype=float)

        if vertex_array.ndim == 2 and vertex_array.shape[1] >= 2 and len(vertex_array) > 0:
            vertex_array = vertex_array[:, :2]

            center = getattr(shape, "center", None)

            if center is None:
                center_array = np.mean(
                    vertex_array,
                    axis=0,
                )
            else:
                center_array = np.asarray(
                    center,
                    dtype=float,
                ).reshape(-1)[:2]

            distances = np.linalg.norm(
                vertex_array - center_array,
                axis=1,
            )

            maximum_distance = float(np.max(distances))

            if maximum_distance > 0.0:
                return maximum_distance

    component_shapes = getattr(shape, "shapes", None)

    if component_shapes is not None:
        component_radii = [
            approximate_shape_radius(component_shape) for component_shape in component_shapes
        ]

        if component_radii:
            return max(component_radii)

    # Conservative fallback for an unsupported obstacle shape.
    return 1.5


def calculate_circular_clearance(
    first_position: np.ndarray,
    first_radius: float,
    second_position: np.ndarray,
    second_radius: float,
) -> float:
    """Calculate clearance between two circular approximations.

    A positive result means separation. Zero means contact.
    A negative result means the circles overlap.
    """
    if first_radius <= 0.0 or second_radius <= 0.0:
        raise ValueError("Both bounding-circle radii must be positive.")

    first_center = np.asarray(
        first_position,
        dtype=float,
    ).reshape(-1)

    second_center = np.asarray(
        second_position,
        dtype=float,
    ).reshape(-1)

    if len(first_center) < 2 or len(second_center) < 2:
        raise ValueError("Both positions must contain x and y coordinates.")

    center_distance = float(np.linalg.norm(first_center[:2] - second_center[:2]))

    return center_distance - first_radius - second_radius


def _position_is_on_road(
    scenario: Scenario,
    position: np.ndarray,
) -> bool:
    """Check whether a point belongs to at least one lanelet."""
    matching_lanelets = scenario.lanelet_network.find_lanelet_by_position([position])

    return bool(matching_lanelets and matching_lanelets[0])


def evaluate_trajectory_safety(
    scenario: Scenario,
    times: np.ndarray,
    positions: np.ndarray,
    *,
    ego_length: float = 4.5,
    ego_width: float = 1.8,
) -> TrajectorySafetyResult:
    """Evaluate road containment and approximate obstacle overlap.

    The vehicle position is treated as the center of a circular
    vehicle approximation. Obstacle shapes are also represented
    by conservative bounding circles.

    Args:
        scenario:
            Loaded CommonRoad scenario.
        times:
            Simulation timestamps in seconds.
        positions:
            Simulated two-dimensional vehicle positions.
        ego_length:
            Approximate ego-vehicle length in metres.
        ego_width:
            Approximate ego-vehicle width in metres.

    Returns:
        Road-containment and obstacle-clearance results.
    """
    timestamp_array = np.asarray(
        times,
        dtype=float,
    )

    position_array = np.asarray(
        positions,
        dtype=float,
    )

    if timestamp_array.ndim != 1:
        raise ValueError("Simulation times must be one-dimensional.")

    if position_array.ndim != 2 or position_array.shape[1] < 2:
        raise ValueError("Positions must have shape (n, 2) or greater.")

    position_array = position_array[:, :2]

    if len(timestamp_array) != len(position_array):
        raise ValueError("Times and positions must have equal lengths.")

    if len(timestamp_array) == 0:
        raise ValueError("At least one trajectory sample is required.")

    if ego_length <= 0.0 or ego_width <= 0.0:
        raise ValueError("Ego-vehicle dimensions must be positive.")

    if not np.isfinite(timestamp_array).all():
        raise ValueError("Simulation times contain invalid values.")

    if not np.isfinite(position_array).all():
        raise ValueError("Trajectory positions contain invalid values.")

    if scenario.dt <= 0.0:
        raise ValueError("The CommonRoad scenario time step must be positive.")

    ego_radius = hypot(
        ego_length / 2.0,
        ego_width / 2.0,
    )

    on_road_mask = np.zeros(
        len(timestamp_array),
        dtype=bool,
    )

    collision_mask = np.zeros(
        len(timestamp_array),
        dtype=bool,
    )

    obstacle_clearances = np.full(
        len(timestamp_array),
        inf,
        dtype=float,
    )

    nearest_obstacle_ids = np.full(
        len(timestamp_array),
        -1,
        dtype=int,
    )

    for sample_index, (
        timestamp,
        ego_position,
    ) in enumerate(zip(timestamp_array, position_array)):
        on_road_mask[sample_index] = _position_is_on_road(
            scenario,
            ego_position,
        )

        scenario_time_step = int(round(timestamp / scenario.dt))

        nearest_clearance = inf
        nearest_obstacle_id = -1

        for obstacle in scenario.static_obstacles:
            obstacle_state = obstacle.initial_state
            obstacle_position = np.asarray(
                obstacle_state.position,
                dtype=float,
            )

            obstacle_radius = approximate_shape_radius(obstacle.obstacle_shape)

            clearance = calculate_circular_clearance(
                ego_position,
                ego_radius,
                obstacle_position,
                obstacle_radius,
            )

            if clearance < nearest_clearance:
                nearest_clearance = clearance
                nearest_obstacle_id = int(obstacle.obstacle_id)

        for obstacle in scenario.dynamic_obstacles:
            obstacle_state = obstacle.state_at_time(scenario_time_step)

            if obstacle_state is None:
                continue

            obstacle_position = np.asarray(
                obstacle_state.position,
                dtype=float,
            )

            obstacle_radius = approximate_shape_radius(obstacle.obstacle_shape)

            clearance = calculate_circular_clearance(
                ego_position,
                ego_radius,
                obstacle_position,
                obstacle_radius,
            )

            if clearance < nearest_clearance:
                nearest_clearance = clearance
                nearest_obstacle_id = int(obstacle.obstacle_id)

        obstacle_clearances[sample_index] = nearest_clearance

        nearest_obstacle_ids[sample_index] = nearest_obstacle_id

        collision_mask[sample_index] = nearest_clearance <= 0.0

    return TrajectorySafetyResult(
        times=timestamp_array,
        positions=position_array,
        on_road_mask=on_road_mask,
        collision_mask=collision_mask,
        obstacle_clearances=obstacle_clearances,
        nearest_obstacle_ids=nearest_obstacle_ids,
    )
