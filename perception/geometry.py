"""Camera bearing and obstacle distance calculations."""

import math

from perception.models import CameraCalibration


# Known obstacle dimensions in metres.
RED_CUBE_WIDTH_M = 1.0
RED_CUBE_HEIGHT_M = 1.0
BLUE_CYLINDER_RADIUS_M = 0.35


def pixel_to_angle(u, v, calibration):
    """Return horizontal and vertical camera angles in degrees."""

    horizontal = math.degrees(
        math.atan((u - calibration.cx) / calibration.fx)
    )

    # Positive vertical angle means above the image centre.
    vertical = math.degrees(
        math.atan((calibration.cy - v) / calibration.fy)
    )

    return horizontal, vertical


def estimate_optical_axis_depth(
    pixel_width,
    real_width_m,
    calibration,
):
    """Estimate optical-axis depth using Z = fW/w."""

    if pixel_width <= 0:
        raise ValueError("pixel_width must be positive.")

    if real_width_m <= 0:
        raise ValueError("real_width_m must be positive.")

    return calibration.fx * real_width_m / pixel_width


def estimate_vertical_depth(
    pixel_height,
    real_height_m,
    calibration,
):
    """Estimate optical-axis depth using Z = f_y H/h."""

    if pixel_height <= 0:
        raise ValueError("pixel_height must be positive.")

    if real_height_m <= 0:
        raise ValueError("real_height_m must be positive.")

    return (
        calibration.fy
        * real_height_m
        / pixel_height
    )


def estimate_cylinder_horizontal_range(
    left_edge,
    right_edge,
    radius_m,
    calibration,
):
    """Estimate radial range from a cylinder's angular silhouette."""

    if right_edge <= left_edge:
        raise ValueError("right_edge must be greater than left_edge.")

    if radius_m <= 0:
        raise ValueError("radius_m must be positive.")

    left_angle = math.atan(
        (left_edge - calibration.cx) / calibration.fx
    )

    right_angle = math.atan(
        (right_edge - calibration.cx) / calibration.fx
    )

    half_angular_width = (right_angle - left_angle) / 2.0

    if half_angular_width <= 0:
        raise ValueError("Invalid cylinder angular silhouette.")

    sine = math.sin(half_angular_width)

    if sine <= 0:
        raise ValueError("Invalid cylinder angular silhouette.")

    return radius_m / sine
