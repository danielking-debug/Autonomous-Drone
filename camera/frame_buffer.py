"""Thread-safe latest-frame buffer for real-time camera processing."""

from dataclasses import dataclass
import threading
import time


@dataclass(frozen=True)
class FrameSnapshot:
    sequence: int
    frame: object
    received_at: float


class LatestFrameBuffer:
    """
    Store only the newest camera frame.

    Older frames are automatically replaced when a newer
    frame arrives before the consumer retrieves them.
    """

    def __init__(self):
        self._condition = threading.Condition()

        self._sequence = 0
        self._latest_frame = None
        self._received_at = None
        self._closed = False

    def publish(self, frame, received_at=None):
        """Publish a new frame and notify waiting consumers."""

        if frame is None:
            raise ValueError("Cannot publish an empty frame.")

        timestamp = (
            time.monotonic()
            if received_at is None
            else received_at
        )

        with self._condition:
            if self._closed:
                raise RuntimeError("Frame buffer is closed.")

            self._sequence += 1
            self._latest_frame = frame
            self._received_at = timestamp

            self._condition.notify_all()

            return self._sequence

    def wait_for_newer(self, last_sequence, timeout=None):
        """
        Wait for a frame newer than last_sequence.

        Returns:
            FrameSnapshot when a newer frame is available.
            None when the timeout expires or the buffer closes.
        """

        with self._condition:
            available = self._condition.wait_for(
                lambda: (
                    self._sequence > last_sequence
                    or self._closed
                ),
                timeout=timeout,
            )

            if not available:
                return None

            if self._sequence <= last_sequence:
                return None

            return FrameSnapshot(
                sequence=self._sequence,
                frame=self._latest_frame,
                received_at=self._received_at,
            )

    def close(self):
        """Stop the buffer and wake any waiting consumers."""

        with self._condition:
            self._closed = True
            self._condition.notify_all()

    @property
    def sequence(self):
        with self._condition:
            return self._sequence

    @property
    def closed(self):
        with self._condition:
            return self._closed
