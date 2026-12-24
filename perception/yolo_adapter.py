"""Convert YOLO detections into standard obstacle observations."""

import math

from perception.geometry import (
    BLUE_CYLINDER_RADIUS_M,
    RED_CUBE_HEIGHT_M,
    estimate_cylinder_horizontal_range,
    estimate_vertical_depth,
    pixel_to_angle,
)

from perception.models import (
    CameraCalibration,
    DistanceType,
    ObstacleDetection,
    PerceptionResult,
)


class YOLOPerceptionAdapter:
    """Convert Ultralytics detection results into perception models."""

    def __init__(self, calibration=None):
        self.calibration = calibration or CameraCalibration()

    def process(self, result):
        """Convert one Ultralytics result into a PerceptionResult."""

        if result is None:
            raise ValueError(
                "YOLO result cannot be None."
            )

        if result.boxes is None:
            return PerceptionResult(
                image_width=self.calibration.image_width,
                image_height=self.calibration.image_height,
                detections=(),
            )

        image_height, image_width = result.orig_shape

        if (
            image_width != self.calibration.image_width
            or image_height != self.calibration.image_height
        ):
            raise ValueError(
                "Image dimensions do not match camera calibration."
            )

        detections = []

        for box in result.boxes:

            raw_coordinates = box.xyxy[0].cpu().tolist()

            # Reject invalid coordinates before rounding or clipping.
            if not all(
                math.isfinite(value)
                for value in raw_coordinates
            ):
                raise ValueError(
                    "Bounding-box coordinates must be finite."
                )

            raw_x1, raw_y1, raw_x2, raw_y2 = raw_coordinates

            # Preserve original coordinates for truncation detection.
            truncated = (
                raw_x1 <= 0
                or raw_y1 <= 0
                or raw_x2 >= image_width
                or raw_y2 >= image_height
            )

            # Clip coordinates to image boundaries.
            x1 = max(0, min(image_width, round(raw_x1)))
            y1 = max(0, min(image_height, round(raw_y1)))
            x2 = max(0, min(image_width, round(raw_x2)))
            y2 = max(0, min(image_height, round(raw_y2)))

            width = x2 - x1
            height = y2 - y1

            if width <= 0 or height <= 0:
                continue

            class_id = int(box.cls[0].item())

            names = result.names
            colour = str(names[class_id])

            centroid = (
                (x1 + x2) / 2.0,
                (y1 + y2) / 2.0,
            )

            bearing, vertical_angle = pixel_to_angle(
                centroid[0],
                centroid[1],
                self.calibration,
            )

            distance_m = None
            distance_type = None
            distance_valid = False

            # Red cube: estimate optical-axis depth using known height.
            if not truncated and colour == "red_cube":

                distance_m = estimate_vertical_depth(
                    height,
                    RED_CUBE_HEIGHT_M,
                    self.calibration,
                )

                distance_type = DistanceType.OPTICAL_AXIS_DEPTH
                distance_valid = True

            # Blue cylinder: estimate horizontal range using silhouette.
            elif not truncated and colour == "blue_cylinder":

                distance_m = estimate_cylinder_horizontal_range(
                    x1,
                    x2,
                    BLUE_CYLINDER_RADIUS_M,
                    self.calibration,
                )

                distance_type = DistanceType.HORIZONTAL_RANGE
                distance_valid = True

            # Green wall currently provides bearing only.
            detections.append(
                ObstacleDetection(
                    colour=colour,
                    bounding_box=(
                        x1,
                        y1,
                        width,
                        height,
                    ),
                    centroid=centroid,
                    area_px=float(width * height),
                    bearing_deg=bearing,
                    vertical_angle_deg=vertical_angle,
                    distance_m=distance_m,
                    distance_type=distance_type,
                    distance_valid=distance_valid,
                    truncated=truncated,
                )
            )

        return PerceptionResult(
            image_width=image_width,
            image_height=image_height,
            detections=tuple(detections),
        )
