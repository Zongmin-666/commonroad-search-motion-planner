"""Tests for reference-path smoothing and geometry."""

import numpy as np

from commonroad_search_planner.reference_path.geometry import (
    build_path_geometry,
    calculate_path_curvature,
    smooth_polyline,
)


def calculate_path_roughness(
    points: np.ndarray,
) -> float:
    """Calculate a simple second-difference roughness metric."""
    second_differences = np.diff(
        points,
        n=2,
        axis=0,
    )

    return float(
        np.sum(
            np.linalg.norm(
                second_differences,
                axis=1,
            )
        )
    )


def test_straight_path_has_zero_curvature() -> None:
    """A straight path should have approximately zero curvature."""
    points = np.column_stack(
        (
            np.linspace(0.0, 20.0, 21),
            np.zeros(21),
        )
    )

    geometry = build_path_geometry(
        points,
        smoothing_window=5,
        smoothing_iterations=2,
        spacing=1.0,
    )

    assert np.allclose(
        geometry.curvature,
        0.0,
        atol=1e-8,
    )

    assert np.allclose(
        geometry.headings_rad,
        0.0,
        atol=1e-8,
    )


def test_smoothing_reduces_path_roughness() -> None:
    """Moving-average smoothing should reduce small oscillations."""
    x_coordinates = np.linspace(
        0.0,
        20.0,
        21,
    )

    y_coordinates = np.array(
        [
            0.0,
            0.4,
            -0.4,
            0.4,
            -0.4,
            0.4,
            -0.4,
            0.4,
            -0.4,
            0.4,
            -0.4,
            0.4,
            -0.4,
            0.4,
            -0.4,
            0.4,
            -0.4,
            0.4,
            -0.4,
            0.4,
            0.0,
        ]
    )

    original_points = np.column_stack(
        (
            x_coordinates,
            y_coordinates,
        )
    )

    smoothed_points = smooth_polyline(
        original_points,
        window_size=5,
        iterations=3,
    )

    assert calculate_path_roughness(
        smoothed_points
    ) < calculate_path_roughness(
        original_points
    )


def test_smoothing_preserves_path_endpoints() -> None:
    """The beginning and end of the path should not move."""
    points = np.column_stack(
        (
            np.linspace(0.0, 10.0, 11),
            np.sin(
                np.linspace(0.0, 2.0, 11)
            ),
        )
    )

    smoothed_points = smooth_polyline(
        points,
        window_size=5,
        iterations=2,
    )

    assert np.allclose(
        smoothed_points[0],
        points[0],
    )

    assert np.allclose(
        smoothed_points[-1],
        points[-1],
    )


def test_circle_arc_has_expected_curvature() -> None:
    """A circular arc should have curvature near one over radius."""
    radius = 10.0

    angles = np.linspace(
        0.0,
        np.pi / 2.0,
        101,
    )

    points = np.column_stack(
        (
            radius * np.cos(angles),
            radius * np.sin(angles),
        )
    )

    curvature = calculate_path_curvature(
        points
    )

    interior_curvature = curvature[5:-5]

    assert np.allclose(
        np.abs(interior_curvature),
        1.0 / radius,
        atol=0.01,
    )