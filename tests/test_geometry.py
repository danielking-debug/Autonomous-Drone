import math
import unittest

from perception.geometry import (
    BLUE_CYLINDER_RADIUS_M,
    estimate_cylinder_horizontal_range,
    estimate_vertical_depth,
)
from perception.models import CameraCalibration


class TestCylinderGeometry(unittest.TestCase):

    def test_off_axis_cylinder_projection_recovers_range(self):
        calibration = CameraCalibration()

        true_range = 6.901362184380703
        centre_bearing = math.radians(-45.0)

        half_angle = math.asin(
            BLUE_CYLINDER_RADIUS_M / true_range
        )

        left_bearing = centre_bearing - half_angle
        right_bearing = centre_bearing + half_angle

        left_pixel = (
            calibration.cx
            + calibration.fx * math.tan(left_bearing)
        )

        right_pixel = (
            calibration.cx
            + calibration.fx * math.tan(right_bearing)
        )

        estimated_range = estimate_cylinder_horizontal_range(
            left_pixel,
            right_pixel,
            BLUE_CYLINDER_RADIUS_M,
            calibration,
        )

        self.assertAlmostEqual(
            estimated_range,
            true_range,
            places=6,
        )


class TestVerticalDepth(unittest.TestCase):

    def test_recovers_depth_from_projected_height(self):
        calibration = CameraCalibration()

        for true_depth in (2.0, 3.0, 4.0, 5.0, 8.0):
            with self.subTest(true_depth=true_depth):
                pixel_height = (
                    calibration.fy / true_depth
                )

                estimated_depth = estimate_vertical_depth(
                    pixel_height,
                    1.0,
                    calibration,
                )

                self.assertAlmostEqual(
                    estimated_depth,
                    true_depth,
                    places=6,
                )

    def test_rejects_zero_pixel_height(self):
        with self.assertRaises(ValueError):
            estimate_vertical_depth(
                0,
                1.0,
                CameraCalibration(),
            )

    def test_rejects_negative_pixel_height(self):
        with self.assertRaises(ValueError):
            estimate_vertical_depth(
                -10,
                1.0,
                CameraCalibration(),
            )

    def test_rejects_non_positive_real_height(self):
        calibration = CameraCalibration()

        with self.assertRaises(ValueError):
            estimate_vertical_depth(
                100,
                0,
                calibration,
            )

        with self.assertRaises(ValueError):
            estimate_vertical_depth(
                100,
                -1,
                calibration,
            )


if __name__ == "__main__":
    unittest.main()
