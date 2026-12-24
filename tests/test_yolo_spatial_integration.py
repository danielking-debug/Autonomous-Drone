import unittest

from types import SimpleNamespace

from perception.models import CameraCalibration
from perception.spatial import detection_to_camera_position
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

    def __init__(self, coordinates, class_id):
        self.xyxy = FakeTensor([coordinates])
        self.cls = FakeTensor([class_id])
        self.conf = FakeTensor([0.95])


class FakeResult:

    def __init__(self, boxes):
        self.boxes = boxes
        self.orig_shape = (960, 1280)
        self.names = {
            0: "red_cube",
            1: "blue_cylinder",
            2: "green_wall",
        }


class TestYOLOSpatialIntegration(unittest.TestCase):

    def setUp(self):
        self.adapter = YOLOPerceptionAdapter(
            CameraCalibration()
        )

    def test_red_cube_produces_camera_position(self):

        result = FakeResult([
            FakeBox([400, 300, 600, 500], 0)
        ])

        perception = self.adapter.process(result)
        detection = perception.detections[0]

        position = detection_to_camera_position(detection)

        self.assertTrue(position.position_valid)
        self.assertIsNotNone(position.forward_m)
        self.assertIsNotNone(position.left_m)
        self.assertIsNone(position.up_m)

        self.assertAlmostEqual(
            position.forward_m,
            detection.distance_m,
        )

    def test_blue_cylinder_produces_camera_position(self):

        result = FakeResult([
            FakeBox([500, 300, 600, 500], 1)
        ])

        perception = self.adapter.process(result)
        detection = perception.detections[0]

        position = detection_to_camera_position(detection)

        self.assertTrue(position.position_valid)
        self.assertIsNotNone(position.forward_m)
        self.assertIsNotNone(position.left_m)

    def test_green_wall_has_no_camera_position(self):

        result = FakeResult([
            FakeBox([500, 300, 700, 600], 2)
        ])

        perception = self.adapter.process(result)
        detection = perception.detections[0]

        position = detection_to_camera_position(detection)

        self.assertFalse(position.position_valid)
        self.assertIsNone(position.forward_m)
        self.assertIsNone(position.left_m)

    def test_truncated_cube_has_no_camera_position(self):

        result = FakeResult([
            FakeBox([-10, 300, 200, 500], 0)
        ])

        perception = self.adapter.process(result)
        detection = perception.detections[0]

        position = detection_to_camera_position(detection)

        self.assertFalse(position.position_valid)


if __name__ == "__main__":
    unittest.main()
