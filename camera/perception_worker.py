"""Background worker for continuous camera perception."""

import threading
import time

from perception import PerceptionPipeline


class PerceptionWorker:
    """Consume the newest available frame and run perception."""

    def __init__(self, frame_buffer, pipeline=None, wait_timeout=0.1):
        self.frame_buffer = frame_buffer
        self.pipeline = pipeline or PerceptionPipeline()
        self.wait_timeout = wait_timeout

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread = None

        self.processed_frames = 0
        self.processing_errors = 0
        self.last_error = None
        self.last_result = None
        self.last_sequence = 0

        self.processing_times_ms = []
        self.frame_ages_ms = []
        self.detection_counts = []

    def start(self):
        """Start the background perception thread."""

        with self._lock:
            if self._thread is not None:
                raise RuntimeError("Perception worker already started.")

            self._thread = threading.Thread(
                target=self._run,
                name="automou-perception-worker",
                daemon=True,
            )
            self._thread.start()

        return True

    def _run(self):
        while not self._stop_event.is_set():
            snapshot = self.frame_buffer.wait_for_newer(
                last_sequence=self.last_sequence,
                timeout=self.wait_timeout,
            )

            if snapshot is None:
                continue

            self.last_sequence = snapshot.sequence

            started = time.perf_counter()
            frame_age_ms = max(
                0.0,
                (started - snapshot.received_at) * 1000,
            )

            try:
                result = self.pipeline.process(snapshot.frame)
                processing_ms = (
                    time.perf_counter() - started
                ) * 1000

                with self._lock:
                    self.processed_frames += 1
                    self.last_result = result
                    self.last_error = None
                    self.processing_times_ms.append(processing_ms)
                    self.frame_ages_ms.append(frame_age_ms)
                    self.detection_counts.append(
                        len(result.detections)
                    )

            except Exception as exc:
                with self._lock:
                    self.processing_errors += 1
                    self.last_error = (
                        f"{type(exc).__name__}: {exc}"
                    )

    def stop(self, timeout=5.0):
        """Request shutdown and wait for the worker to finish."""

        self._stop_event.set()

        with self._lock:
            thread = self._thread

        if thread is not None:
            thread.join(timeout=timeout)

            if thread.is_alive():
                raise TimeoutError(
                    "Perception worker did not stop within timeout."
                )

    def get_statistics(self):
        """Return a thread-safe snapshot of worker statistics."""

        with self._lock:
            return {
                "processed_frames": self.processed_frames,
                "processing_errors": self.processing_errors,
                "last_error": self.last_error,
                "last_sequence": self.last_sequence,
                "last_result": self.last_result,
                "processing_times_ms": list(
                    self.processing_times_ms
                ),
                "frame_ages_ms": list(self.frame_ages_ms),
                "detection_counts": list(
                    self.detection_counts
                ),
                "running": (
                    self._thread is not None
                    and self._thread.is_alive()
                ),
            }
