"""Extract obstacle candidates from segmented colour masks."""

import cv2


class ObstacleDetector:

    def __init__(self, min_contour_area=300.0):
        if min_contour_area < 0:
            raise ValueError("min_contour_area cannot be negative.")

        self.min_contour_area = float(min_contour_area)

    def detect(self, mask):
        contours, _ = cv2.findContours(
            mask.copy(),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        candidates = []

        for contour in contours:
            area = float(cv2.contourArea(contour))

            if area < self.min_contour_area:
                continue

            x, y, width, height = cv2.boundingRect(contour)

            if width <= 0 or height <= 0:
                continue

            moments = cv2.moments(contour)

            if moments["m00"]:
                centroid = (
                    moments["m10"] / moments["m00"],
                    moments["m01"] / moments["m00"],
                )
            else:
                centroid = (
                    x + width / 2.0,
                    y + height / 2.0,
                )

            candidates.append({
                "bounding_box": (
                    int(x), int(y), int(width), int(height)
                ),
                "centroid": (
                    float(centroid[0]),
                    float(centroid[1]),
                ),
                "area_px": area,
            })

        return sorted(
            candidates,
            key=lambda item: (
                item["bounding_box"][0],
                item["bounding_box"][1],
            ),
        )

    @staticmethod
    def is_truncated(bounding_box, image_width, image_height):
        x, y, width, height = bounding_box

        return (
            x <= 0
            or y <= 0
            or x + width >= image_width
            or y + height >= image_height
        )
