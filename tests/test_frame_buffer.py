import threading
import time
import unittest

from camera.frame_buffer import LatestFrameBuffer


class TestLatestFrameBuffer(unittest.TestCase):

    def setUp(self):
        self.buffer = LatestFrameBuffer()

    def tearDown(self):
        self.buffer.close()

    def test_publishes_and_retrieves_frame(self):
        frame = b"frame-1"

        sequence = self.buffer.publish(frame)

        result = self.buffer.wait_for_newer(
            last_sequence=0,
            timeout=0.1,
        )

        self.assertEqual(sequence, 1)
        self.assertEqual(result.frame, frame)
        self.assertEqual(result.sequence, 1)

    def test_only_latest_frame_is_returned(self):
        self.buffer.publish(b"frame-1")
        self.buffer.publish(b"frame-2")
        self.buffer.publish(b"frame-3")

        result = self.buffer.wait_for_newer(0, timeout=0.1)

        self.assertEqual(result.frame, b"frame-3")
        self.assertEqual(result.sequence, 3)

    def test_sequence_tracks_published_frames(self):
        self.buffer.publish(b"one")
        self.buffer.publish(b"two")
        self.buffer.publish(b"three")

        self.assertEqual(self.buffer.sequence, 3)

    def test_returns_none_when_no_new_frame_arrives(self):
        result = self.buffer.wait_for_newer(
            last_sequence=0,
            timeout=0.05,
        )

        self.assertIsNone(result)

    def test_waiting_consumer_receives_new_frame(self):
        results = []

        def consumer():
            result = self.buffer.wait_for_newer(
                last_sequence=0,
                timeout=2,
            )
            results.append(result)

        thread = threading.Thread(target=consumer)
        thread.start()

        time.sleep(0.05)
        self.buffer.publish(b"live-frame")

        thread.join(timeout=2)

        self.assertFalse(thread.is_alive())
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].frame, b"live-frame")

    def test_close_wakes_waiting_consumer(self):
        results = []

        def consumer():
            results.append(
                self.buffer.wait_for_newer(
                    last_sequence=0,
                    timeout=2,
                )
            )

        thread = threading.Thread(target=consumer)
        thread.start()

        time.sleep(0.05)
        self.buffer.close()

        thread.join(timeout=2)

        self.assertFalse(thread.is_alive())
        self.assertIsNone(results[0])

    def test_rejects_empty_frame(self):
        with self.assertRaises(ValueError):
            self.buffer.publish(None)

    def test_rejects_publish_after_close(self):
        self.buffer.close()

        with self.assertRaises(RuntimeError):
            self.buffer.publish(b"frame")


if __name__ == "__main__":
    unittest.main()
