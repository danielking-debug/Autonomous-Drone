import unittest

from perception.geometry import (
    BLUE_CYLINDER_RADIUS_M,
    RED_CUBE_HEIGHT_M,
    estimate_cylinder_horizontal_range,
    estimate_vertical_depth,
)
from perception.models import (
    CameraCalibration,
    DistanceType,
)
from perception.yolo_adapter import YOLOPerceptionAdapter


class FakeTensor:

    def __init__(self, values):
        self.values = values

    def __getitem__(self, index):
        return FakeTensor(self.values[index])

    def cpu(self):
        return self

    def tolist(self):
        return self.values

    def item(self):
        return self.values


class FakeBox:

    def __init__(self, coordinates, class_id, confidence=0.95):
        self.xyxy = FakeTensor([coordinates])
        self.cls = FakeTensor([class_id])
        self.conf = FakeTensor([confidence])


class FakeResult:

    def __init__(self, boxes):
        self.boxes = boxes
        self.orig_shape = (960, 1280)
        self.names = {
            0: "red_cube",
            1: "blue_cylinder",
            2: "green_wall",
        }


class TestYOLOPerceptionAdapter(unittest.TestCase):

    def setUp(self):
        self.calibration = CameraCalibration()
        self.adapter = YOLOPerceptionAdapter(
            self.calibration
        )

    def test_red_cube_estimates_depth_from_bbox_height(self):

        result = FakeResult([
            FakeBox([400, 300, 600, 500], 0)
        ])

        output = self.adapter.process(result)
        detection = output.detections[0]

        expected = estimate_vertical_depth(
            200,
            RED_CUBE_HEIGHT_M,
            self.calibration,
        )

        self.assertEqual(
            detection.distance_type,
            DistanceType.OPTICAL_AXIS_DEPTH,
        )

        self.assertAlmostEqual(
            detection.distance_m,
            expected,
            places=6,
        )

        self.assertTrue(detection.distance_valid)

    def test_blue_cylinder_estimates_horizontal_range(self):

        result = FakeResult([
            FakeBox([500, 300, 600, 500], 1)
        ])

        output = self.adapter.process(result)
        detection = output.detections[0]

        expected = estimate_cylinder_horizontal_range(
            500,
            600,
            BLUE_CYLINDER_RADIUS_M,
            self.calibration,
        )

        self.assertEqual(
            detection.distance_type,
            DistanceType.HORIZONTAL_RANGE,
        )

        self.assertAlmostEqual(
            detection.distance_m,
            expected,
        )

        self.assertTrue(detection.distance_valid)

    def test_green_wall_has_bearing_only(self):

        result = FakeResult([
            FakeBox([500, 300, 700, 600], 2)
        ])

        output = self.adapter.process(result)
        detection = output.detections[0]

        self.assertIsNone(detection.distance_m)
        self.assertIsNone(detection.distance_type)
        self.assertFalse(detection.distance_valid)

    def test_truncated_detection_has_no_distance(self):

        result = FakeResult([
            FakeBox([-10, 300, 200, 500], 0)
        ])

        output = self.adapter.process(result)
        detection = output.detections[0]

        self.assertTrue(detection.truncated)
        self.assertIsNone(detection.distance_m)
        self.assertFalse(detection.distance_valid)

    def test_empty_result(self):

        result = FakeResult([])

        output = self.adapter.process(result)

        self.assertEqual(output.image_width, 1280)
        self.assertEqual(output.image_height, 960)
        self.assertEqual(output.detections, ())


if __name__ == "__main__":
    unittest.main()
