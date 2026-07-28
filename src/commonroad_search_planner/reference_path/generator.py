"""Generate continuous reference paths from lanelet routes."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from commonroad.scenario.scenario import Scenario

from commonroad_search_planner.graph.weighted_lanelet_graph import (
    LaneletEdge,
)


@dataclass(frozen=True, slots=True)
class ReferencePath:
    """Continuous geometric path generated from a lanelet route."""

    route_lanelet_ids: tuple[int, ...]
    raw_points: np.ndarray
    points: np.ndarray
    cumulative_distances: np.ndarray

    @property
    def length(self) -> float:
        """Return the total path length."""
        return float(self.cumulative_distances[-1])


def calculate_cumulative_distances(
    points: np.ndarray,
) -> np.ndarray:
    """Calculate cumulative distance along a polyline."""
    path_points = np.asarray(points, dtype=float)

    if path_points.ndim != 2 or path_points.shape[1] < 2:
        raise ValueError(
            "Path points must have shape (n, 2) or greater."
        )

    if len(path_points) == 0:
        raise ValueError(
            "The path must contain at least one point."
        )

    if len(path_points) == 1:
        return np.array([0.0], dtype=float)

    segment_vectors = np.diff(
        path_points[:, :2],
        axis=0,
    )

    segment_lengths = np.linalg.norm(
        segment_vectors,
        axis=1,
    )

    return np.concatenate(
        (
            np.array([0.0]),
            np.cumsum(segment_lengths),
        )
    )


def remove_consecutive_duplicate_points(
    points: np.ndarray,
    *,
    tolerance: float = 1e-8,
) -> np.ndarray:
    """Remove consecutive points which are almost identical."""
    path_points = np.asarray(points, dtype=float)

    if path_points.ndim != 2 or path_points.shape[1] < 2:
        raise ValueError(
            "Path points must have shape (n, 2) or greater."
        )

    if len(path_points) <= 1:
        return path_points[:, :2].copy()

    differences = np.diff(
        path_points[:, :2],
        axis=0,
    )

    distances = np.linalg.norm(
        differences,
        axis=1,
    )

    keep_mask = np.concatenate(
        (
            np.array([True]),
            distances > tolerance,
        )
    )

    return path_points[keep_mask, :2]


def resample_polyline(
    points: np.ndarray,
    *,
    spacing: float = 1.0,
) -> np.ndarray:
    """Resample a polyline using approximately uniform spacing."""
    if spacing <= 0.0:
        raise ValueError(
            "The resampling spacing must be positive."
        )

    clean_points = remove_consecutive_duplicate_points(
        points
    )

    if len(clean_points) < 2:
        raise ValueError(
            "At least two different path points are required."
        )

    cumulative_distances = calculate_cumulative_distances(
        clean_points
    )

    total_length = float(cumulative_distances[-1])

    if total_length <= 0.0:
        raise ValueError(
            "The path must have a positive total length."
        )

    sample_distances = np.arange(
        0.0,
        total_length,
        spacing,
    )

    if (
        len(sample_distances) == 0
        or not np.isclose(
            sample_distances[-1],
            total_length,
        )
    ):
        sample_distances = np.append(
            sample_distances,
            total_length,
        )

    x_coordinates = np.interp(
        sample_distances,
        cumulative_distances,
        clean_points[:, 0],
    )

    y_coordinates = np.interp(
        sample_distances,
        cumulative_distances,
        clean_points[:, 1],
    )

    return np.column_stack(
        (
            x_coordinates,
            y_coordinates,
        )
    )


def _get_lanelet_centerline(
    scenario: Scenario,
    lanelet_id: int,
) -> np.ndarray:
    """Return a lanelet's two-dimensional centerline."""
    lanelet = scenario.lanelet_network.find_lanelet_by_id(
        lanelet_id
    )

    centerline = np.asarray(
        lanelet.center_vertices,
        dtype=float,
    )

    if (
        centerline.ndim != 2
        or centerline.shape[1] < 2
        or len(centerline) < 2
    ):
        raise ValueError(
            f"Lanelet {lanelet_id} has an invalid centerline."
        )

    return centerline[:, :2]


def _find_route_edge(
    graph: Mapping[int, Sequence[LaneletEdge]],
    source_id: int,
    target_id: int,
) -> LaneletEdge:
    """Find one edge between consecutive route lanelets."""
    matching_edge = next(
        (
            edge
            for edge in graph[source_id]
            if edge.target_id == target_id
        ),
        None,
    )

    if matching_edge is None:
        raise ValueError(
            f"No graph edge exists from "
            f"{source_id} to {target_id}."
        )

    return matching_edge


def _nearest_point_index(
    points: np.ndarray,
    reference_point: np.ndarray,
) -> int:
    """Return the point index nearest to a reference point."""
    distances = np.linalg.norm(
        points - reference_point,
        axis=1,
    )

    return int(np.argmin(distances))


def _unit_tangent(
    points: np.ndarray,
    index: int,
) -> np.ndarray:
    """Estimate the unit tangent at one path point."""
    if index < len(points) - 1:
        direction = points[index + 1] - points[index]
    else:
        direction = points[index] - points[index - 1]

    direction_norm = float(np.linalg.norm(direction))

    if direction_norm <= 1e-9:
        return np.array([1.0, 0.0])

    return direction / direction_norm


def _sample_cubic_bezier(
    start_point: np.ndarray,
    first_control_point: np.ndarray,
    second_control_point: np.ndarray,
    end_point: np.ndarray,
    *,
    sample_count: int,
) -> np.ndarray:
    """Sample a cubic Bézier transition curve."""
    if sample_count < 4:
        raise ValueError(
            "A Bézier transition requires at least four samples."
        )

    parameters = np.linspace(
        0.0,
        1.0,
        sample_count,
    )[:, None]

    inverse_parameters = 1.0 - parameters

    return (
        inverse_parameters**3 * start_point
        + 3.0
        * inverse_parameters**2
        * parameters
        * first_control_point
        + 3.0
        * inverse_parameters
        * parameters**2
        * second_control_point
        + parameters**3 * end_point
    )


def _append_segment(
    collected_points: list[np.ndarray],
    segment: np.ndarray,
) -> None:
    """Append one path segment without duplicating its first point."""
    clean_segment = remove_consecutive_duplicate_points(
        segment
    )

    if len(clean_segment) == 0:
        return

    if not collected_points:
        collected_points.extend(clean_segment)
        return

    distance = float(
        np.linalg.norm(
            collected_points[-1] - clean_segment[0]
        )
    )

    start_index = 1 if distance <= 1e-8 else 0

    collected_points.extend(
        clean_segment[start_index:]
    )


def generate_reference_path(
    scenario: Scenario,
    graph: Mapping[int, Sequence[LaneletEdge]],
    route: Sequence[int],
    *,
    start_position: np.ndarray | None = None,
    spacing: float = 1.0,
    lane_change_distance: float = 12.0,
    lane_change_samples: int = 20,
) -> ReferencePath:
    """Generate a continuous path from an ordered lanelet route.

    Normal successor lanelets are joined using their centerlines.
    Lane-change connections use cubic Bézier transitions.
    """
    route_ids = tuple(
        int(lanelet_id)
        for lanelet_id in route
    )

    if not route_ids:
        raise ValueError(
            "The lanelet route must not be empty."
        )

    if lane_change_distance <= 0.0:
        raise ValueError(
            "The lane-change distance must be positive."
        )

    missing_ids = set(route_ids) - set(graph)

    if missing_ids:
        raise ValueError(
            "Route lanelets are missing from the graph: "
            f"{sorted(missing_ids)}"
        )

    collected_points: list[np.ndarray] = []

    first_centerline = _get_lanelet_centerline(
        scenario,
        route_ids[0],
    )

    if start_position is None:
        entry_index = 0
    else:
        initial_position = np.asarray(
            start_position,
            dtype=float,
        ).reshape(-1)

        if len(initial_position) < 2:
            raise ValueError(
                "The initial position must contain x and y."
            )

        entry_index = _nearest_point_index(
            first_centerline,
            initial_position[:2],
        )

    for route_index, current_lanelet_id in enumerate(
        route_ids
    ):
        current_centerline = _get_lanelet_centerline(
            scenario,
            current_lanelet_id,
        )

        is_final_lanelet = (
            route_index == len(route_ids) - 1
        )

        if is_final_lanelet:
            _append_segment(
                collected_points,
                current_centerline[entry_index:],
            )
            break

        next_lanelet_id = route_ids[
            route_index + 1
        ]

        next_centerline = _get_lanelet_centerline(
            scenario,
            next_lanelet_id,
        )

        route_edge = _find_route_edge(
            graph,
            current_lanelet_id,
            next_lanelet_id,
        )

        if route_edge.maneuver == "follow":
            _append_segment(
                collected_points,
                current_centerline[entry_index:],
            )

            entry_index = 0
            continue

        current_distances = calculate_cumulative_distances(
            current_centerline
        )

        remaining_distance = float(
            current_distances[-1]
            - current_distances[entry_index]
        )

        transition_start_distance = min(
            max(remaining_distance * 0.25, 2.0),
            max(remaining_distance * 0.65, 2.0),
        )

        transition_start_coordinate = (
            current_distances[entry_index]
            + transition_start_distance
        )

        transition_start_index = int(
            np.searchsorted(
                current_distances,
                transition_start_coordinate,
                side="left",
            )
        )

        transition_start_index = min(
            transition_start_index,
            len(current_centerline) - 1,
        )

        _append_segment(
            collected_points,
            current_centerline[
                entry_index : transition_start_index + 1
            ],
        )

        transition_start_point = current_centerline[
            transition_start_index
        ]

        nearest_target_index = _nearest_point_index(
            next_centerline,
            transition_start_point,
        )

        next_distances = calculate_cumulative_distances(
            next_centerline
        )

        available_target_distance = float(
            next_distances[-1]
            - next_distances[nearest_target_index]
        )

        target_advance_distance = min(
            lane_change_distance,
            max(available_target_distance * 0.8, 0.0),
        )

        transition_end_coordinate = (
            next_distances[nearest_target_index]
            + target_advance_distance
        )

        transition_end_index = int(
            np.searchsorted(
                next_distances,
                transition_end_coordinate,
                side="left",
            )
        )

        transition_end_index = min(
            transition_end_index,
            len(next_centerline) - 1,
        )

        transition_end_point = next_centerline[
            transition_end_index
        ]

        start_tangent = _unit_tangent(
            current_centerline,
            transition_start_index,
        )

        end_tangent = _unit_tangent(
            next_centerline,
            transition_end_index,
        )

        chord_length = float(
            np.linalg.norm(
                transition_end_point
                - transition_start_point
            )
        )

        control_distance = max(
            chord_length * 0.5,
            1.0,
        )

        first_control_point = (
            transition_start_point
            + start_tangent * control_distance
        )

        second_control_point = (
            transition_end_point
            - end_tangent * control_distance
        )

        lane_change_curve = _sample_cubic_bezier(
            transition_start_point,
            first_control_point,
            second_control_point,
            transition_end_point,
            sample_count=lane_change_samples,
        )

        _append_segment(
            collected_points,
            lane_change_curve,
        )

        entry_index = transition_end_index

    raw_points = remove_consecutive_duplicate_points(
        np.asarray(collected_points)
    )

    resampled_points = resample_polyline(
        raw_points,
        spacing=spacing,
    )

    cumulative_distances = calculate_cumulative_distances(
        resampled_points
    )

    if not np.isfinite(resampled_points).all():
        raise ValueError(
            "The generated reference path contains "
            "non-finite coordinates."
        )

    return ReferencePath(
        route_lanelet_ids=route_ids,
        raw_points=raw_points,
        points=resampled_points,
        cumulative_distances=cumulative_distances,
    )