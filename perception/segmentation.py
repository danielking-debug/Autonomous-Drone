"""HSV colour segmentation utilities."""

import cv2
import numpy as np


HSV_RANGES = {
    "RED": (
        (np.array([0, 20, 20], dtype=np.uint8),
         np.array([5, 255, 255], dtype=np.uint8)),
        (np.array([175, 20, 20], dtype=np.uint8),
         np.array([179, 255, 255], dtype=np.uint8)),
    ),
    "GREEN": (
        (np.array([50, 40, 40], dtype=np.uint8),
         np.array([70, 255, 255], dtype=np.uint8)),
    ),
    "BLUE": (
        (np.array([105, 40, 40], dtype=np.uint8),
         np.array([135, 255, 255], dtype=np.uint8)),
    ),
}


class ColourSegmenter:

    def __init__(self, kernel_size=5):
        if kernel_size < 1 or kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd integer.")

        self.kernel = np.ones(
            (kernel_size, kernel_size),
            dtype=np.uint8,
        )

    def create_mask(self, hsv_image, colour):
        colour = colour.upper()

        if colour not in HSV_RANGES:
            raise ValueError(f"Unsupported colour: {colour}")

        mask = np.zeros(hsv_image.shape[:2], dtype=np.uint8)

        for lower, upper in HSV_RANGES[colour]:
            mask = cv2.bitwise_or(
                mask,
                cv2.inRange(hsv_image, lower, upper),
            )

        return mask

    def clean_mask(self, mask):
        opened = cv2.morphologyEx(
            mask,
            cv2.MORPH_OPEN,
            self.kernel,
        )

        return cv2.morphologyEx(
            opened,
            cv2.MORPH_CLOSE,
            self.kernel,
        )

    def segment(self, frame):
        if frame is None or not isinstance(frame, np.ndarray):
            raise ValueError("frame must be a valid OpenCV image.")

        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("frame must be a three-channel BGR image.")

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        return {
            colour: self.clean_mask(
                self.create_mask(hsv, colour)
            )
            for colour in HSV_RANGES
        }
