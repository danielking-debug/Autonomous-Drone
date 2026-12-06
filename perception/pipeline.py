"""Frame-to-obstacle perception pipeline."""

import numpy as np

from perception.detection import ObstacleDetector
from perception.geometry import (
    BLUE_CYLINDER_RADIUS_M,
    RED_CUBE_WIDTH_M,
    estimate_cylinder_horizontal_range,
    estimate_optical_axis_depth,
    pixel_to_angle,
)
from perception.models import (
    CameraCalibration,
    DistanceType,
    ObstacleDetection,
    PerceptionResult,
)
from perception.segmentation import ColourSegmenter


class PerceptionPipeline:
    """
    Convert a BGR camera frame into structured obstacle observations.

    This component does not communicate with PX4, MAVSDK,
    mission execution, or flight-control components.
    """

    def __init__(
        self,
        calibration=None,
        min_contour_area=300.0,
        morphology_kernel_size=5,
    ):
        self.calibration = calibration or CameraCalibration()

        self.segmenter = ColourSegmenter(
            morphology_kernel_size
        )

        self.detector = ObstacleDetector(
            min_contour_area
        )

    def process(self, frame):
        if frame is None or not isinstance(frame, np.ndarray):
            raise ValueError("frame must be a valid OpenCV image.")

        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("frame must be a three-channel BGR image.")

        image_height, image_width = frame.shape[:2]

        expected_width = self.calibration.image_width
        expected_height = self.calibration.image_height

        if (
            image_width != expected_width
            or image_height != expected_height
        ):
            raise ValueError(
                "Frame dimensions do not match camera calibration: "
                f"expected {expected_width}x{expected_height}, "
                f"received {image_width}x{image_height}."
            )

        masks = self.segmenter.segment(frame)
        detections = []

        for colour, mask in masks.items():
            candidates = self.detector.detect(mask)

            for candidate in candidates:
                x, y, width, height = candidate["bounding_box"]

                centre_x, centre_y = candidate["centroid"]

                bearing, vertical_angle = pixel_to_angle(
                    centre_x,
                    centre_y,
                    self.calibration,
                )

                truncated = self.detector.is_truncated(
                    candidate["bounding_box"],
                    image_width,
                    image_height,
                )

                distance_m = None
                distance_type = None
                distance_valid = False

                # Never estimate range from an incomplete silhouette.
                if not truncated and colour == "RED":
                    distance_m = estimate_optical_axis_depth(
                        width,
                        RED_CUBE_WIDTH_M,
                        self.calibration,
                    )

                    distance_type = DistanceType.OPTICAL_AXIS_DEPTH
                    distance_valid = True

                elif not truncated and colour == "BLUE":
                    distance_m = estimate_cylinder_horizontal_range(
                        x,
                        x + width,
                        BLUE_CYLINDER_RADIUS_M,
                        self.calibration,
                    )

                    distance_type = DistanceType.HORIZONTAL_RANGE
                    distance_valid = True

                # Green has bearing only. No validated range model exists.
                detections.append(
                    ObstacleDetection(
                        colour=colour,
                        bounding_box=candidate["bounding_box"],
                        centroid=candidate["centroid"],
                        area_px=candidate["area_px"],
                        bearing_deg=bearing,
                        vertical_angle_deg=vertical_angle,
                        distance_m=distance_m,
                        distance_type=distance_type,
                        distance_valid=distance_valid,
                        truncated=truncated,
                    )
                )

        detections.sort(
            key=lambda detection: (
                detection.bounding_box[0],
                detection.bounding_box[1],
                detection.colour,
            )
        )

        return PerceptionResult(
            image_width=image_width,
            image_height=image_height,
            detections=tuple(detections),
        )
