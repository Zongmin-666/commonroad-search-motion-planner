"""Animation utilities for vehicle path tracking."""

from dataclasses import dataclass
from math import cos, degrees, isinf, sin
from pathlib import Path

import numpy as np
from commonroad.planning.planning_problem import PlanningProblem
from commonroad.scenario.scenario import Scenario
from commonroad.visualization.mp_renderer import MPRenderer
from matplotlib import pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Polygon

from commonroad_search_planner.control.tracking_simulator import (
    TrackingResult,
)
from commonroad_search_planner.reference_path.geometry import (
    PathGeometry,
)
from commonroad_search_planner.safety.trajectory_validator import (
    TrajectorySafetyResult,
)


@dataclass(frozen=True, slots=True)
class TrackingAnimationConfig:
    """Configuration of the vehicle-tracking GIF."""

    fps: int = 12
    max_frames: int = 180
    dpi: int = 110
    ego_length: float = 4.5
    ego_width: float = 1.8
    rear_axle_to_center: float = 1.0

    def __post_init__(self) -> None:
        """Validate animation parameters."""
        if self.fps <= 0:
            raise ValueError("The animation frame rate must be positive.")

        if self.max_frames < 2:
            raise ValueError("The animation requires at least two frames.")

        if self.dpi <= 0:
            raise ValueError("The animation DPI must be positive.")

        if self.ego_length <= 0.0:
            raise ValueError("The ego-vehicle length must be positive.")

        if self.ego_width <= 0.0:
            raise ValueError("The ego-vehicle width must be positive.")

        if not (0.0 <= self.rear_axle_to_center <= self.ego_length):
            raise ValueError("The rear-axle offset must lie within the vehicle length.")


def build_animation_frame_indices(
    sample_count: int,
    *,
    max_frames: int,
) -> np.ndarray:
    """Select approximately uniform trajectory samples."""
    if sample_count < 2:
        raise ValueError("At least two trajectory samples are required.")

    if max_frames < 2:
        raise ValueError("At least two animation frames are required.")

    frame_count = min(
        sample_count,
        max_frames,
    )

    frame_indices = np.linspace(
        0,
        sample_count - 1,
        num=frame_count,
        dtype=int,
    )

    return np.unique(frame_indices)


def calculate_vehicle_polygon(
    rear_axle_position: np.ndarray,
    yaw: float,
    *,
    length: float,
    width: float,
    rear_axle_to_center: float,
) -> np.ndarray:
    """Calculate the corners of an oriented vehicle rectangle."""
    position = np.asarray(
        rear_axle_position,
        dtype=float,
    ).reshape(-1)

    if len(position) < 2:
        raise ValueError("The vehicle position must contain x and y.")

    if not np.isfinite(position[:2]).all():
        raise ValueError("The vehicle position contains invalid values.")

    if not np.isfinite(yaw):
        raise ValueError("The vehicle yaw must be finite.")

    if length <= 0.0:
        raise ValueError("The vehicle length must be positive.")

    if width <= 0.0:
        raise ValueError("The vehicle width must be positive.")

    if not 0.0 <= rear_axle_to_center <= length:
        raise ValueError("The rear-axle offset must lie within the vehicle length.")

    heading_vector = np.array(
        [
            cos(yaw),
            sin(yaw),
        ],
        dtype=float,
    )

    lateral_vector = np.array(
        [
            -sin(yaw),
            cos(yaw),
        ],
        dtype=float,
    )

    vehicle_center = position[:2] + rear_axle_to_center * heading_vector

    half_length = length / 2.0
    half_width = width / 2.0

    front_center = vehicle_center + half_length * heading_vector

    rear_center = vehicle_center - half_length * heading_vector

    return np.array(
        [
            front_center + half_width * lateral_vector,
            front_center - half_width * lateral_vector,
            rear_center - half_width * lateral_vector,
            rear_center + half_width * lateral_vector,
        ],
        dtype=float,
    )


def save_tracking_animation(
    scenario: Scenario,
    planning_problem: PlanningProblem,
    path_geometry: PathGeometry,
    tracking_result: TrackingResult,
    safety_result: TrajectorySafetyResult,
    output_path: str | Path,
    *,
    config: TrackingAnimationConfig | None = None,
) -> Path:
    """Create and save an animated vehicle-tracking GIF."""
    animation_config = config if config is not None else TrackingAnimationConfig()

    sample_count = len(tracking_result.times)

    if sample_count < 2:
        raise ValueError("The tracking result must contain at least two samples.")

    if sample_count != len(safety_result.times):
        raise ValueError("Tracking and safety results must have equal sample counts.")

    if sample_count != len(tracking_result.positions):
        raise ValueError("Tracking times and positions must have equal sample counts.")

    destination = Path(output_path).expanduser().resolve()

    if destination.suffix.lower() != ".gif":
        raise ValueError("The animation output must use the .gif extension.")

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    renderer = MPRenderer(figsize=(10, 14))

    scenario.draw(renderer)
    planning_problem.draw(renderer)
    renderer.render()

    figure = plt.gcf()
    axis = plt.gca()

    axis.plot(
        path_geometry.smoothed_points[:, 0],
        path_geometry.smoothed_points[:, 1],
        linewidth=4,
        color="orange",
        alpha=0.8,
        label="Reference path",
        zorder=35,
    )

    axis.scatter(
        path_geometry.smoothed_points[-1, 0],
        path_geometry.smoothed_points[-1, 1],
        s=80,
        marker="x",
        color="red",
        label="Goal",
        zorder=42,
    )

    (trajectory_line,) = axis.plot(
        [],
        [],
        linewidth=3,
        color="purple",
        label="Driven trajectory",
        zorder=40,
    )

    (heading_line,) = axis.plot(
        [],
        [],
        linewidth=2,
        color="black",
        zorder=44,
    )

    (target_marker,) = axis.plot(
        [],
        [],
        marker="o",
        markersize=5,
        linestyle="none",
        color="blue",
        label="Lookahead target",
        zorder=43,
    )

    initial_polygon = calculate_vehicle_polygon(
        tracking_result.positions[0],
        float(tracking_result.yaws[0]),
        length=animation_config.ego_length,
        width=animation_config.ego_width,
        rear_axle_to_center=(animation_config.rear_axle_to_center),
    )

    vehicle_patch = Polygon(
        initial_polygon,
        closed=True,
        facecolor="tab:green",
        edgecolor="black",
        linewidth=1.5,
        label="Ego vehicle",
        zorder=45,
    )

    axis.add_patch(vehicle_patch)

    information_text = axis.text(
        0.02,
        0.98,
        "",
        transform=axis.transAxes,
        horizontalalignment="left",
        verticalalignment="top",
        fontsize=10,
        bbox={
            "boxstyle": "round,pad=0.4",
            "facecolor": "white",
            "edgecolor": "gray",
            "alpha": 0.9,
        },
        zorder=50,
    )

    axis.set_title(
        "Pure Pursuit Vehicle Tracking Animation",
        fontsize=15,
    )

    axis.set_aspect(
        "equal",
        adjustable="box",
    )

    axis.legend(loc="upper right")

    frame_indices = build_animation_frame_indices(
        sample_count,
        max_frames=animation_config.max_frames,
    )

    def update(
        frame_number: int,
    ) -> tuple[object, ...]:
        """Update the animation artists for one frame."""
        sample_index = int(frame_indices[frame_number])

        current_position = tracking_result.positions[sample_index]

        current_yaw = float(tracking_result.yaws[sample_index])

        trajectory_line.set_data(
            tracking_result.x_positions[: sample_index + 1],
            tracking_result.y_positions[: sample_index + 1],
        )

        vehicle_polygon = calculate_vehicle_polygon(
            current_position,
            current_yaw,
            length=animation_config.ego_length,
            width=animation_config.ego_width,
            rear_axle_to_center=(animation_config.rear_axle_to_center),
        )

        vehicle_patch.set_xy(vehicle_polygon)

        safe_sample = bool(
            safety_result.on_road_mask[sample_index]
            and not safety_result.collision_mask[sample_index]
        )

        vehicle_patch.set_facecolor("tab:green" if safe_sample else "tab:red")

        heading_length = 4.0

        heading_direction = np.array(
            [
                cos(current_yaw),
                sin(current_yaw),
            ],
            dtype=float,
        )

        heading_end = current_position + heading_length * heading_direction

        heading_line.set_data(
            [
                current_position[0],
                heading_end[0],
            ],
            [
                current_position[1],
                heading_end[1],
            ],
        )

        target_index = int(
            np.clip(
                tracking_result.target_indices[sample_index],
                0,
                len(path_geometry.smoothed_points) - 1,
            )
        )

        target_point = path_geometry.smoothed_points[target_index]

        target_marker.set_data(
            [target_point[0]],
            [target_point[1]],
        )

        clearance = float(safety_result.obstacle_clearances[sample_index])

        clearance_text = "n/a" if isinf(clearance) else f"{clearance:.2f} m"

        safety_text = "SAFE" if safe_sample else "UNSAFE"

        current_time = float(tracking_result.times[sample_index])

        current_speed = float(tracking_result.speeds[sample_index])

        steering_angle = float(tracking_result.steering_angles[sample_index])

        current_steering_degrees = degrees(steering_angle)

        current_tracking_error = float(tracking_result.lateral_errors[sample_index])

        information_text.set_text(
            "\n".join(
                (
                    f"Time: {current_time:.1f} s",
                    f"Speed: {current_speed:.2f} m/s",
                    (f"Steering: {current_steering_degrees:.1f}°"),
                    (f"Tracking error: {current_tracking_error:.2f} m"),
                    (f"Obstacle clearance: {clearance_text}"),
                    f"Status: {safety_text}",
                )
            )
        )

        return (
            trajectory_line,
            vehicle_patch,
            heading_line,
            target_marker,
            information_text,
        )

    animation = FuncAnimation(
        figure,
        update,
        frames=len(frame_indices),
        interval=(1000.0 / animation_config.fps),
        repeat=True,
        blit=False,
        cache_frame_data=False,
    )

    writer = PillowWriter(fps=animation_config.fps)

    animation.save(
        destination,
        writer=writer,
        dpi=animation_config.dpi,
    )

    plt.close(figure)

    return destination
