import time
import unittest
from unittest.mock import Mock

import numpy as np

from camera.frame_buffer import LatestFrameBuffer
from camera.perception_worker import PerceptionWorker

try:
    from camera.gazebo_subscriber import GazeboCameraSubscriber
    GAZEBO_AVAILABLE = True
    GAZEBO_IMPORT_ERROR = None
except ImportError as exc:
    GazeboCameraSubscriber = None
    GAZEBO_AVAILABLE = False
    GAZEBO_IMPORT_ERROR = str(exc)


class FakeImage:
    def __init__(
        self,
        width=1280,
        height=960,
        pixel_format_type=3,
        step=None,
        data=None,
    ):
        self.width = width
        self.height = height
        self.pixel_format_type = pixel_format_type
        self.step = step if step is not None else width * 3
        self.data = (
            data
            if data is not None
            else bytes([255, 0, 0]) * (width * height)
        )


@unittest.skipUnless(
    GAZEBO_AVAILABLE,
    f"Gazebo Python dependencies unavailable: {GAZEBO_IMPORT_ERROR}",
)
class TestGazeboCameraSubscriber(unittest.TestCase):

    def setUp(self):
        self.buffer = LatestFrameBuffer()
        self.subscriber = GazeboCameraSubscriber(
            frame_buffer=self.buffer
        )

    def tearDown(self):
        self.subscriber.stop()
        self.buffer.close()

    def test_decodes_rgb_frame_into_bgr(self):
        rgb_pixel = bytes([255, 0, 0])
        image = FakeImage(
            width=1280,
            height=960,
            data=rgb_pixel * (1280 * 960),
        )

        self.subscriber._image_callback(image)

        snapshot = self.buffer.wait_for_newer(0, timeout=0.1)

        self.assertIsNotNone(snapshot)
        self.assertEqual(snapshot.frame.shape, (960, 1280, 3))
        self.assertEqual(
            snapshot.frame[0, 0].tolist(),
            [0, 0, 255],
        )

    def test_rejects_unsupported_pixel_format(self):
        image = FakeImage(pixel_format_type=8)

        self.subscriber._image_callback(image)

        stats = self.subscriber.get_statistics()

        self.assertEqual(stats["frames_received"], 0)
        self.assertEqual(stats["frames_rejected"], 1)
        self.assertIn("Unsupported pixel format", stats["last_error"])

    def test_rejects_wrong_image_dimensions(self):
        image = FakeImage(width=640, height=480)

        self.subscriber._image_callback(image)

        stats = self.subscriber.get_statistics()

        self.assertEqual(stats["frames_received"], 0)
        self.assertEqual(stats["frames_rejected"], 1)

    def test_rejects_invalid_payload_size(self):
        image = FakeImage(data=b"invalid")

        self.subscriber._image_callback(image)

        stats = self.subscriber.get_statistics()

        self.assertEqual(stats["frames_received"], 0)
        self.assertEqual(stats["frames_rejected"], 1)
        self.assertIn("payload size mismatch", stats["last_error"])


class TestPerceptionWorker(unittest.TestCase):

    def setUp(self):
        self.buffer = LatestFrameBuffer()

    def tearDown(self):
        self.buffer.close()

    def test_processes_published_frame(self):
        pipeline = Mock()
        pipeline.process.return_value = Mock(detections=())

        worker = PerceptionWorker(
            frame_buffer=self.buffer,
            pipeline=pipeline,
        )

        worker.start()

        try:
            frame = np.zeros((960, 1280, 3), dtype=np.uint8)
            self.buffer.publish(frame)

            deadline = time.monotonic() + 3

            while time.monotonic() < deadline:
                if worker.get_statistics()["processed_frames"] > 0:
                    break
                time.sleep(0.01)

            stats = worker.get_statistics()

            self.assertEqual(stats["processed_frames"], 1)
            self.assertEqual(stats["processing_errors"], 0)
            pipeline.process.assert_called_once()

        finally:
            worker.stop()

    def test_records_processing_errors(self):
        pipeline = Mock()
        pipeline.process.side_effect = ValueError("test failure")

        worker = PerceptionWorker(
            frame_buffer=self.buffer,
            pipeline=pipeline,
        )

        worker.start()

        try:
            frame = np.zeros((960, 1280, 3), dtype=np.uint8)
            self.buffer.publish(frame)

            deadline = time.monotonic() + 3

            while time.monotonic() < deadline:
                if worker.get_statistics()["processing_errors"] > 0:
                    break
                time.sleep(0.01)

            stats = worker.get_statistics()

            self.assertEqual(stats["processing_errors"], 1)
            self.assertIn("test failure", stats["last_error"])

        finally:
            worker.stop()

    def test_worker_stops_cleanly(self):
        worker = PerceptionWorker(frame_buffer=self.buffer)

        worker.start()
        worker.stop()

        self.assertFalse(worker.get_statistics()["running"])


if __name__ == "__main__":
    unittest.main()
