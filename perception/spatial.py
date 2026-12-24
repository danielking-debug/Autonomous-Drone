"""Convert obstacle detections into camera and body-relative positions."""

import math
from dataclasses import dataclass

from perception.models import (
    DistanceType,
    ObstacleDetection,
)


# Camera mounting position relative to drone body origin.
# Coordinate convention: X forward, Y left, Z up.
# Verified against the x500_mono_cam Gazebo model SDF.
CAMERA_LOCAL_POSITION = (
    0.12,
    0.03,
    0.242,
)


@dataclass(frozen=True)
class CameraRelativePosition:
    """Obstacle position relative to the camera-link frame."""

    forward_m: float | None
    left_m: float | None
    up_m: float | None

    distance_type: DistanceType | None
    position_valid: bool


@dataclass(frozen=True)
class BodyRelativePosition:
    """Obstacle position relative to the drone body frame."""

    forward_m: float | None
    left_m: float | None
    up_m: float | None

    position_valid: bool


def detection_to_camera_position(detection):
    """Convert a detection into camera-relative coordinates.

    Positive bearing means the obstacle is to the camera's right.
    Positive left coordinates therefore use the negative bearing.

    Only detections with valid distance estimates produce positions.
    """

    if not isinstance(detection, ObstacleDetection):
        raise TypeError(
            "detection must be an ObstacleDetection instance."
        )

    if detection.truncated or not detection.distance_valid:
        return CameraRelativePosition(
            forward_m=None,
            left_m=None,
            up_m=None,
            distance_type=detection.distance_type,
            position_valid=False,
        )

    if detection.distance_m is None:
        raise ValueError(
            "A valid distance measurement is required."
        )

    if not math.isfinite(detection.distance_m):
        raise ValueError(
            "Distance must be finite."
        )

    if detection.distance_m <= 0:
        raise ValueError(
            "Distance must be positive."
        )

    if not math.isfinite(detection.bearing_deg):
        raise ValueError(
            "Bearing must be finite."
        )

    bearing_rad = math.radians(detection.bearing_deg)

    if detection.distance_type == DistanceType.OPTICAL_AXIS_DEPTH:

        # Optical-axis depth is the forward camera distance.
        forward = detection.distance_m

        # Convert bearing into a lateral offset.
        left = -forward * math.tan(bearing_rad)

    elif detection.distance_type == DistanceType.HORIZONTAL_RANGE:

        # Horizontal range is the radial distance in the XY plane.
        forward = detection.distance_m * math.cos(bearing_rad)
        left = -detection.distance_m * math.sin(bearing_rad)

    else:
        raise ValueError(
            "Unsupported or missing distance type."
        )

    return CameraRelativePosition(
        forward_m=forward,
        left_m=left,
        up_m=None,
        distance_type=detection.distance_type,
        position_valid=True,
    )


def camera_position_to_body_position(position):
    """Transform camera-relative coordinates into drone body coordinates.

    The simulated camera and drone body axes are aligned.

    The camera mounting translation is added to the obstacle position.

    Unknown coordinates remain unknown.
    """

    if not isinstance(position, CameraRelativePosition):
        raise TypeError(
            "position must be a CameraRelativePosition instance."
        )

    if not position.position_valid:
        return BodyRelativePosition(
            forward_m=None,
            left_m=None,
            up_m=None,
            position_valid=False,
        )

    camera_x, camera_y, camera_z = CAMERA_LOCAL_POSITION

    forward = (
        position.forward_m + camera_x
        if position.forward_m is not None
        else None
    )

    left = (
        position.left_m + camera_y
        if position.left_m is not None
        else None
    )

    up = (
        position.up_m + camera_z
        if position.up_m is not None
        else None
    )

    return BodyRelativePosition(
        forward_m=forward,
        left_m=left,
        up_m=up,
        position_valid=True,
    )
