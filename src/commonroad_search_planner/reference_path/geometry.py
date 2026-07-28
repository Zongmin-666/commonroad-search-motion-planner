"""Smoothing and geometric analysis of reference paths."""

from dataclasses import dataclass
from math import inf

import numpy as np

from commonroad_search_planner.reference_path.generator import (
    calculate_cumulative_distances,
    remove_consecutive_duplicate_points,
    resample_polyline,
)


@dataclass(frozen=True, slots=True)
class PathGeometry:
    """Smoothed path together with heading and curvature data."""

    original_points: np.ndarray
    smoothed_points: np.ndarray
    cumulative_distances: np.ndarray
    headings_rad: np.ndarray
    curvature: np.ndarray

    @property
    def length(self) -> float:
        """Return the length of the smoothed path."""
        return float(self.cumulative_distances[-1])

    @property
    def max_absolute_curvature(self) -> float:
        """Return the maximum absolute path curvature."""
        return float(np.max(np.abs(self.curvature)))

    @property
    def minimum_turning_radius(self) -> float:
        """Estimate the minimum turning radius from curvature."""
        maximum_curvature = self.max_absolute_curvature

        if maximum_curvature <= 1e-9:
            return inf

        return 1.0 / maximum_curvature


def _validate_path_points(
    points: np.ndarray,
    *,
    minimum_count: int = 2,
) -> np.ndarray:
    """Validate and return two-dimensional path points."""
    path_points = np.asarray(points, dtype=float)

    if (
        path_points.ndim != 2
        or path_points.shape[1] < 2
    ):
        raise ValueError(
            "Path points must have shape (n, 2) or greater."
        )

    path_points = path_points[:, :2]

    if len(path_points) < minimum_count:
        raise ValueError(
            f"The path must contain at least "
            f"{minimum_count} points."
        )

    if not np.isfinite(path_points).all():
        raise ValueError(
            "The path contains non-finite coordinates."
        )

    return path_points


def smooth_polyline(
    points: np.ndarray,
    *,
    window_size: int = 7,
    iterations: int = 3,
    preserved_endpoint_count: int = 2,
) -> np.ndarray:
    """Smooth a path using repeated moving-average filtering.

    Args:
        points:
            Original two-dimensional path points.
        window_size:
            Number of neighbouring points used by the filter.
            It must be an odd integer.
        iterations:
            Number of smoothing passes.
        preserved_endpoint_count:
            Number of points preserved at each end of the path.

    Returns:
        Smoothed two-dimensional path.
    """
    path_points = _validate_path_points(
        points,
        minimum_count=3,
    )

    path_points = remove_consecutive_duplicate_points(
        path_points
    )

    if window_size < 3 or window_size % 2 == 0:
        raise ValueError(
            "The smoothing window must be an odd integer "
            "greater than or equal to three."
        )

    if window_size > len(path_points):
        raise ValueError(
            "The smoothing window must not exceed "
            "the number of path points."
        )

    if iterations < 1:
        raise ValueError(
            "The number of smoothing iterations "
            "must be positive."
        )

    if preserved_endpoint_count < 1:
        raise ValueError(
            "At least one endpoint point must be preserved."
        )

    if preserved_endpoint_count * 2 >= len(path_points):
        raise ValueError(
            "Too many endpoint points are being preserved."
        )

    original_points = path_points.copy()
    smoothed_points = path_points.copy()

    padding_size = window_size // 2

    smoothing_kernel = np.full(
        window_size,
        1.0 / window_size,
        dtype=float,
    )

    for _ in range(iterations):
        padded_x = np.pad(
            smoothed_points[:, 0],
            padding_size,
            mode="edge",
        )

        padded_y = np.pad(
            smoothed_points[:, 1],
            padding_size,
            mode="edge",
        )

        filtered_x = np.convolve(
            padded_x,
            smoothing_kernel,
            mode="valid",
        )

        filtered_y = np.convolve(
            padded_y,
            smoothing_kernel,
            mode="valid",
        )

        candidate_points = np.column_stack(
            (
                filtered_x,
                filtered_y,
            )
        )

        candidate_points[
            :preserved_endpoint_count
        ] = original_points[
            :preserved_endpoint_count
        ]

        candidate_points[
            -preserved_endpoint_count:
        ] = original_points[
            -preserved_endpoint_count:
        ]

        smoothed_points = candidate_points

    return smoothed_points


def calculate_path_headings(
    points: np.ndarray,
) -> np.ndarray:
    """Calculate the heading angle at every path point."""
    path_points = _validate_path_points(
        points,
        minimum_count=3,
    )

    cumulative_distances = (
        calculate_cumulative_distances(path_points)
    )

    x_derivative = np.gradient(
        path_points[:, 0],
        cumulative_distances,
    )

    y_derivative = np.gradient(
        path_points[:, 1],
        cumulative_distances,
    )

    headings = np.arctan2(
        y_derivative,
        x_derivative,
    )

    return np.unwrap(headings)


def calculate_path_curvature(
    points: np.ndarray,
) -> np.ndarray:
    """Calculate signed geometric curvature along a path."""
    path_points = _validate_path_points(
        points,
        minimum_count=3,
    )

    cumulative_distances = (
        calculate_cumulative_distances(path_points)
    )

    x_derivative = np.gradient(
        path_points[:, 0],
        cumulative_distances,
    )

    y_derivative = np.gradient(
        path_points[:, 1],
        cumulative_distances,
    )

    x_second_derivative = np.gradient(
        x_derivative,
        cumulative_distances,
    )

    y_second_derivative = np.gradient(
        y_derivative,
        cumulative_distances,
    )

    numerator = (
        x_derivative * y_second_derivative
        - y_derivative * x_second_derivative
    )

    denominator = (
        x_derivative**2
        + y_derivative**2
    ) ** 1.5

    curvature = np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator),
        where=denominator > 1e-9,
    )

    return curvature


def build_path_geometry(
    points: np.ndarray,
    *,
    smoothing_window: int = 7,
    smoothing_iterations: int = 3,
    spacing: float = 1.0,
) -> PathGeometry:
    """Smooth, resample, and analyse a reference path."""
    original_points = remove_consecutive_duplicate_points(
        _validate_path_points(
            points,
            minimum_count=3,
        )
    )

    initially_smoothed_points = smooth_polyline(
        original_points,
        window_size=smoothing_window,
        iterations=smoothing_iterations,
    )

    smoothed_points = resample_polyline(
        initially_smoothed_points,
        spacing=spacing,
    )

    cumulative_distances = (
        calculate_cumulative_distances(
            smoothed_points
        )
    )

    headings = calculate_path_headings(
        smoothed_points
    )

    curvature = calculate_path_curvature(
        smoothed_points
    )

    if not np.isfinite(headings).all():
        raise ValueError(
            "The calculated headings contain invalid values."
        )

    if not np.isfinite(curvature).all():
        raise ValueError(
            "The calculated curvature contains invalid values."
        )

    return PathGeometry(
        original_points=original_points,
        smoothed_points=smoothed_points,
        cumulative_distances=cumulative_distances,
        headings_rad=headings,
        curvature=curvature,
    )