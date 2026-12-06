import unittest

import cv2
import numpy as np

from perception import (
    CameraCalibration,
    DistanceType,
    PerceptionPipeline,
)
from perception.geometry import (
    estimate_cylinder_horizontal_range,
    estimate_optical_axis_depth,
    pixel_to_angle,
)


class TestPerceptionPipeline(unittest.TestCase):

    def setUp(self):
        self.pipeline = PerceptionPipeline()
        self.frame = np.zeros(
            (960, 1280, 3),
            dtype=np.uint8,
        )

    def add_obstacle(self, colour, top_left, bottom_right):
        bgr = {
            "RED": (0, 0, 255),
            "GREEN": (0, 255, 0),
            "BLUE": (255, 0, 0),
        }[colour]

        cv2.rectangle(
            self.frame,
            top_left,
            bottom_right,
            bgr,
            thickness=-1,
        )

    def test_detects_all_three_obstacle_colours(self):
        self.add_obstacle("RED", (900, 250), (1020, 420))
        self.add_obstacle("GREEN", (450, 350), (750, 500))
        self.add_obstacle("BLUE", (100, 400), (220, 540))

        result = self.pipeline.process(self.frame)

        colours = {
            detection.colour
            for detection in result.detections
        }

        self.assertEqual(
            colours,
            {"RED", "GREEN", "BLUE"},
        )

        self.assertEqual(len(result.detections), 3)

    def test_empty_frame_returns_no_detections(self):
        result = self.pipeline.process(self.frame)
        self.assertEqual(result.detections, ())

    def test_red_uses_optical_axis_depth(self):
        self.add_obstacle("RED", (900, 250), (1020, 420))

        result = self.pipeline.process(self.frame)

        detection = next(
            item for item in result.detections
            if item.colour == "RED"
        )

        self.assertTrue(detection.distance_valid)

        self.assertEqual(
            detection.distance_type,
            DistanceType.OPTICAL_AXIS_DEPTH,
        )

        self.assertGreater(detection.distance_m, 0)

    def test_blue_uses_horizontal_range(self):
        self.add_obstacle("BLUE", (100, 400), (220, 540))

        result = self.pipeline.process(self.frame)

        detection = next(
            item for item in result.detections
            if item.colour == "BLUE"
        )

        self.assertTrue(detection.distance_valid)

        self.assertEqual(
            detection.distance_type,
            DistanceType.HORIZONTAL_RANGE,
        )

        self.assertGreater(detection.distance_m, 0)

    def test_green_has_bearing_but_no_distance(self):
        self.add_obstacle("GREEN", (450, 350), (750, 500))

        result = self.pipeline.process(self.frame)

        detection = next(
            item for item in result.detections
            if item.colour == "GREEN"
        )

        self.assertIsInstance(detection.bearing_deg, float)
        self.assertFalse(detection.distance_valid)
        self.assertIsNone(detection.distance_m)
        self.assertIsNone(detection.distance_type)

    def test_truncated_object_has_no_distance(self):
        self.add_obstacle("RED", (1190, 300), (1279, 500))

        result = self.pipeline.process(self.frame)

        detection = next(
            item for item in result.detections
            if item.colour == "RED"
        )

        self.assertTrue(detection.truncated)
        self.assertFalse(detection.distance_valid)
        self.assertIsNone(detection.distance_m)

    def test_same_colour_objects_remain_separate(self):
        self.add_obstacle("BLUE", (100, 300), (180, 400))
        self.add_obstacle("BLUE", (400, 300), (480, 400))

        result = self.pipeline.process(self.frame)

        blue = [
            item for item in result.detections
            if item.colour == "BLUE"
        ]

        self.assertEqual(len(blue), 2)

    def test_rejects_wrong_frame_dimensions(self):
        wrong_size = np.zeros(
            (480, 640, 3),
            dtype=np.uint8,
        )

        with self.assertRaisesRegex(
            ValueError,
            "do not match camera calibration",
        ):
            self.pipeline.process(wrong_size)

    def test_rejects_invalid_frame(self):
        with self.assertRaises(ValueError):
            self.pipeline.process(None)


class TestPerceptionGeometry(unittest.TestCase):

    def setUp(self):
        self.calibration = CameraCalibration()

    def test_principal_point_has_zero_bearing(self):
        horizontal, vertical = pixel_to_angle(
            640,
            480,
            self.calibration,
        )

        self.assertAlmostEqual(horizontal, 0.0)
        self.assertAlmostEqual(vertical, 0.0)

    def test_pixel_right_of_centre_has_positive_bearing(self):
        horizontal, _ = pixel_to_angle(
            740,
            480,
            self.calibration,
        )

        self.assertGreater(horizontal, 0.0)

    def test_optical_axis_depth(self):
        depth = estimate_optical_axis_depth(
            100,
            1.0,
            self.calibration,
        )

        self.assertAlmostEqual(
            depth,
            self.calibration.fx / 100,
        )

    def test_cylinder_range_is_positive(self):
        distance = estimate_cylinder_horizontal_range(
            590,
            690,
            0.35,
            self.calibration,
        )

        self.assertGreater(distance, 0.0)

    def test_rejects_zero_pixel_width(self):
        with self.assertRaises(ValueError):
            estimate_optical_axis_depth(
                0,
                1.0,
                self.calibration,
            )

    def test_rejects_invalid_cylinder_edges(self):
        with self.assertRaises(ValueError):
            estimate_cylinder_horizontal_range(
                100,
                100,
                0.35,
                self.calibration,
            )

    def test_rejects_invalid_calibration(self):
        with self.assertRaises(ValueError):
            CameraCalibration(fx=0)


if __name__ == "__main__":
    unittest.main()
