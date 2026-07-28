"""Tests for tracking-animation helper functions."""

import numpy as np

from commonroad_search_planner.visualization.vehicle_tracking_animation import (
    TrackingAnimationConfig,
    build_animation_frame_indices,
    calculate_vehicle_polygon,
)


def test_frame_indices_include_start_and_end() -> None:
    """Selected frames should cover the full trajectory."""
    indices = build_animation_frame_indices(
        100,
        max_frames=10,
    )

    assert len(indices) == 10
    assert indices[0] == 0
    assert indices[-1] == 99
    assert np.all(np.diff(indices) > 0)


def test_frame_count_is_limited_by_sample_count() -> None:
    """A short trajectory should retain every sample."""
    indices = build_animation_frame_indices(
        5,
        max_frames=20,
    )

    assert np.array_equal(
        indices,
        np.arange(5),
    )


def test_vehicle_polygon_contains_four_corners() -> None:
    """The vehicle representation should be a rectangle."""
    polygon = calculate_vehicle_polygon(
        np.array([0.0, 0.0]),
        0.0,
        length=4.0,
        width=2.0,
        rear_axle_to_center=1.0,
    )

    assert polygon.shape == (4, 2)
    assert np.isfinite(polygon).all()


def test_default_animation_config_is_valid() -> None:
    """The default animation configuration should be usable."""
    config = TrackingAnimationConfig()

    assert config.fps > 0
    assert config.max_frames >= 2