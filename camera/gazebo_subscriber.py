"""Gazebo camera subscriber and image decoder."""

import threading
import time

import cv2
import numpy as np
import gz.transport
from gz.msgs.image_pb2 import Image

from camera.frame_buffer import LatestFrameBuffer


DEFAULT_CAMERA_TOPIC = (
    "/world/automou_obstacles/model/x500_mono_cam_0/"
    "link/camera_link/sensor/imager/image"
)

RGB_INT8 = 3


class GazeboCameraSubscriber:
    """
    Receive Gazebo camera images and publish decoded BGR frames.

    Image processing is deliberately excluded from the callback.
    """

    def __init__(
        self,
        frame_buffer=None,
        topic=DEFAULT_CAMERA_TOPIC,
        expected_width=1280,
        expected_height=960,
    ):
        self.frame_buffer = frame_buffer or LatestFrameBuffer()

        self.topic = topic
        self.expected_width = expected_width
        self.expected_height = expected_height

        self.node = gz.transport.Node()

        self._lock = threading.Lock()
        self._started = False
        self._stopped = False

        self.frames_received = 0
        self.frames_rejected = 0
        self.last_error = None
        self.last_received_at = None

    def start(self):
        """Start receiving Gazebo camera messages."""

        with self._lock:
            if self._started:
                raise RuntimeError("Camera subscriber already started.")

            if self._stopped:
                raise RuntimeError("Camera subscriber has been stopped.")

            subscribed = self.node.subscribe(
                Image,
                self.topic,
                self._image_callback,
            )

            if subscribed is False:
                raise RuntimeError(
                    f"Failed to subscribe to camera topic: {self.topic}"
                )

            self._started = True

        return True

    def _image_callback(self, message):
        """Decode an incoming Gazebo image and publish its frame."""

        try:
            if message.pixel_format_type != RGB_INT8:
                raise ValueError(
                    "Unsupported pixel format: "
                    f"{message.pixel_format_type}"
                )

            if (
                message.width != self.expected_width
                or message.height != self.expected_height
            ):
                raise ValueError(
                    "Unexpected image dimensions: "
                    f"{message.width}x{message.height}"
                )

            expected_step = message.width * 3

            if message.step != expected_step:
                raise ValueError(
                    f"Unexpected image step: {message.step}"
                )

            expected_bytes = message.step * message.height

            if len(message.data) != expected_bytes:
                raise ValueError(
                    "Image payload size mismatch: "
                    f"expected {expected_bytes}, "
                    f"received {len(message.data)}"
                )

            rgb_frame = np.frombuffer(
                message.data,
                dtype=np.uint8,
            ).reshape(
                message.height,
                message.width,
                3,
            )

            bgr_frame = cv2.cvtColor(
                rgb_frame,
                cv2.COLOR_RGB2BGR,
            )

            received_at = time.monotonic()

            self.frame_buffer.publish(
                bgr_frame,
                received_at=received_at,
            )

            with self._lock:
                self.frames_received += 1
                self.last_received_at = received_at
                self.last_error = None

        except Exception as exc:
            with self._lock:
                self.frames_rejected += 1
                self.last_error = (
                    f"{type(exc).__name__}: {exc}"
                )

    def stop(self):
        """Stop receiving camera messages."""

        with self._lock:
            if self._stopped:
                return

            self._stopped = True
            started = self._started
            self._started = False

        if started:
            self.node.unsubscribe(self.topic)

    def get_statistics(self):
        """Return a snapshot of subscriber statistics."""

        with self._lock:
            return {
                "frames_received": self.frames_received,
                "frames_rejected": self.frames_rejected,
                "last_error": self.last_error,
                "last_received_at": self.last_received_at,
                "started": self._started,
                "stopped": self._stopped,
            }
