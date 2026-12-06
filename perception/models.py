"""Data models shared by the perception subsystem."""

from dataclasses import dataclass
from enum import Enum


class DistanceType(str, Enum):
    OPTICAL_AXIS_DEPTH = "optical_axis_depth"
    HORIZONTAL_RANGE = "horizontal_range"


@dataclass(frozen=True)
class CameraCalibration:
    fx: float = 539.9363327026367
    fy: float = 539.9363708496094
    cx: float = 640.0
    cy: float = 480.0
    image_width: int = 1280
    image_height: int = 960

    def __post_init__(self):
        if self.fx <= 0 or self.fy <= 0:
            raise ValueError("Camera focal lengths must be positive.")
        if self.image_width <= 0 or self.image_height <= 0:
            raise ValueError("Camera dimensions must be positive.")


@dataclass(frozen=True)
class ObstacleDetection:
    colour: str
    bounding_box: tuple[int, int, int, int]
    centroid: tuple[float, float]
    area_px: float
    bearing_deg: float
    vertical_angle_deg: float
    distance_m: float | None = None
    distance_type: DistanceType | None = None
    distance_valid: bool = False
    truncated: bool = False


@dataclass(frozen=True)
class PerceptionResult:
    image_width: int
    image_height: int
    detections: tuple[ObstacleDetection, ...]
