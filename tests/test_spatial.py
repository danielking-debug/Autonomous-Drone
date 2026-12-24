import unittest

from perception.models import DistanceType, ObstacleDetection
from perception.spatial import (
    detection_to_camera_position,
    camera_position_to_body_position,
)


class TestSpatialEstimation(unittest.TestCase):

    def create_detection(
        self,
        bearing=0.0,
        distance=5.0,
        distance_type=DistanceType.OPTICAL_AXIS_DEPTH,
        distance_valid=True,
        truncated=False,
    ):
        return ObstacleDetection(
            colour="RED",
            bounding_box=(500, 400, 100, 100),
            centroid=(550.0, 450.0),
            area_px=10000.0,
            bearing_deg=bearing,
            vertical_angle_deg=0.0,
            distance_m=distance,
            distance_type=distance_type,
            distance_valid=distance_valid,
            truncated=truncated,
        )

    def test_optical_depth_at_zero_bearing(self):
        position = detection_to_camera_position(
            self.create_detection()
        )
        self.assertTrue(position.position_valid)
        self.assertAlmostEqual(position.forward_m, 5.0)
        self.assertAlmostEqual(position.left_m, 0.0)
        self.assertIsNone(position.up_m)

    def test_optical_depth_right_of_camera(self):
        position = detection_to_camera_position(
            self.create_detection(bearing=30.0)
        )
        self.assertAlmostEqual(position.forward_m, 5.0)
        self.assertAlmostEqual(
            position.left_m, -5.0 * 0.577350269, places=6
        )

    def test_optical_depth_left_of_camera(self):
        position = detection_to_camera_position(
            self.create_detection(bearing=-30.0)
        )
        self.assertAlmostEqual(position.forward_m, 5.0)
        self.assertAlmostEqual(
            position.left_m, 2.886751345, places=6
        )

    def test_horizontal_range_at_zero_bearing(self):
        position = detection_to_camera_position(
            self.create_detection(
                distance_type=DistanceType.HORIZONTAL_RANGE
            )
        )
        self.assertAlmostEqual(position.forward_m, 5.0)
        self.assertAlmostEqual(position.left_m, 0.0)

    def test_horizontal_range_right_of_camera(self):
        position = detection_to_camera_position(
            self.create_detection(
                bearing=30.0,
                distance_type=DistanceType.HORIZONTAL_RANGE,
            )
        )
        self.assertAlmostEqual(
            position.forward_m, 5.0 * 0.866025404, places=6
        )
        self.assertAlmostEqual(position.left_m, -2.5, places=6)

    def test_bearing_only_detection_has_no_position(self):
        detection = self.create_detection(
            distance=None,
            distance_type=None,
            distance_valid=False,
        )
        position = detection_to_camera_position(detection)
        self.assertFalse(position.position_valid)
        self.assertIsNone(position.forward_m)
        self.assertIsNone(position.left_m)
        self.assertIsNone(position.up_m)

    def test_truncated_detection_has_no_position(self):
        position = detection_to_camera_position(
            self.create_detection(truncated=True)
        )
        self.assertFalse(position.position_valid)
        self.assertIsNone(position.forward_m)
        self.assertIsNone(position.left_m)

    def test_rejects_non_detection_input(self):
        with self.assertRaises(TypeError):
            detection_to_camera_position(None)

    def test_rejects_zero_distance(self):
        with self.assertRaises(ValueError):
            detection_to_camera_position(
                self.create_detection(distance=0.0)
            )

    def test_rejects_negative_distance(self):
        with self.assertRaises(ValueError):
            detection_to_camera_position(
                self.create_detection(distance=-2.0)
            )

    def test_rejects_infinite_distance(self):
        with self.assertRaises(ValueError):
            detection_to_camera_position(
                self.create_detection(distance=float("inf"))
            )

    def test_camera_position_to_body_position(self):
        camera = detection_to_camera_position(
            self.create_detection()
        )
        body = camera_position_to_body_position(camera)

        self.assertTrue(body.position_valid)
        self.assertAlmostEqual(body.forward_m, 5.12)
        self.assertAlmostEqual(body.left_m, 0.03)
        self.assertIsNone(body.up_m)

    def test_body_position_preserves_unknown_coordinates(self):
        camera = detection_to_camera_position(
            self.create_detection(bearing=30.0)
        )
        body = camera_position_to_body_position(camera)

        self.assertAlmostEqual(body.forward_m, 5.12)
        self.assertAlmostEqual(
            body.left_m,
            0.03 - (5.0 * 0.577350269),
            places=6,
        )
        self.assertIsNone(body.up_m)

    def test_invalid_camera_position_remains_invalid(self):
        detection = self.create_detection(
            distance=None,
            distance_type=None,
            distance_valid=False,
        )
        camera = detection_to_camera_position(detection)
        body = camera_position_to_body_position(camera)

        self.assertFalse(body.position_valid)
        self.assertIsNone(body.forward_m)
        self.assertIsNone(body.left_m)
        self.assertIsNone(body.up_m)

    def test_rejects_invalid_camera_position_input(self):
        with self.assertRaises(TypeError):
            camera_position_to_body_position(None)


if __name__ == "__main__":
    unittest.main()
