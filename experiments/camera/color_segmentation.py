import cv2
import numpy as np


IMAGE_PATH = "experiments/camera/obstacle_scene.png"

OUTPUT_PATH = "experiments/camera/obstacle_segmentation.png"

MIN_CONTOUR_AREA = 300

MAX_HORIZONTAL_GAP = 250

MIN_VERTICAL_OVERLAP = 0.5

# Reduced-lighting HSV thresholds.
RED_LOW_LOWER = [0, 20, 20]
RED_LOW_UPPER = [5, 255, 255]

RED_HIGH_LOWER = [175, 20, 20]
RED_HIGH_UPPER = [179, 255, 255]

GREEN_LOWER = [50, 40, 40]
GREEN_UPPER = [70, 255, 255]

BLUE_LOWER = [105, 40, 40]
BLUE_UPPER = [135, 255, 255]


def create_mask(hsv, lower, upper):
    lower = np.array(lower, dtype=np.uint8)
    upper = np.array(upper, dtype=np.uint8)

    return cv2.inRange(hsv, lower, upper)


def clean_mask(mask):
    kernel = np.ones((5, 5), np.uint8)

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    return mask


def vertical_overlap(box_a, box_b):
    _, y1, _, h1 = box_a
    _, y2, _, h2 = box_b

    overlap = max(
        0,
        min(y1 + h1, y2 + h2) - max(y1, y2)
    )

    return overlap / min(h1, h2)


def horizontal_gap(box_a, box_b):
    x1, _, w1, _ = box_a
    x2, _, w2, _ = box_b

    if x1 <= x2:
        return max(0, x2 - (x1 + w1))

    return max(0, x1 - (x2 + w2))


def should_merge(box_a, box_b):
    gap = horizontal_gap(box_a, box_b)

    overlap = vertical_overlap(box_a, box_b)

    return (
        gap <= MAX_HORIZONTAL_GAP
        and overlap >= MIN_VERTICAL_OVERLAP
    )


def group_boxes(boxes):
    groups = list(boxes)

    changed = True

    while changed:
        changed = False

        for i in range(len(groups)):
            if changed:
                break

            for j in range(i + 1, len(groups)):
                if should_merge(groups[i], groups[j]):

                    x1, y1, w1, h1 = groups[i]
                    x2, y2, w2, h2 = groups[j]

                    left = min(x1, x2)
                    top = min(y1, y2)

                    right = max(
                        x1 + w1,
                        x2 + w2
                    )

                    bottom = max(
                        y1 + h1,
                        y2 + h2
                    )

                    merged_box = (
                        left,
                        top,
                        right - left,
                        bottom - top
                    )

                    groups[i] = merged_box

                    groups.pop(j)

                    changed = True
                    break

    return groups


def detect_objects(mask, label, output, color):
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    boxes = []

    for contour in contours:
        area = cv2.contourArea(contour)

        if area < MIN_CONTOUR_AREA:
            continue

        boxes.append(
            cv2.boundingRect(contour)
        )

    grouped_boxes = group_boxes(boxes)

    print(f"\n===== {label} DETECTION =====")

    print("Original contours:", len(boxes))
    print("Grouped regions:", len(grouped_boxes))

    for index, box in enumerate(grouped_boxes, start=1):
        x, y, width, height = box

        center_x = x + width // 2
        center_y = y + height // 2

        cv2.rectangle(
            output,
            (x, y),
            (x + width, y + height),
            color,
            3
        )

        cv2.putText(
            output,
            f"{label} {index}",
            (x, max(y - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2
        )

        print(f"\n{label} region {index}")
        print("Bounding box:", x, y, width, height)
        print("Center:", center_x, center_y)

    return len(grouped_boxes)


def main():
    print("===== AUTOMOU CONTOUR GROUPING =====")

    image = cv2.imread(IMAGE_PATH)

    if image is None:
        raise FileNotFoundError(
            f"Could not load image: {IMAGE_PATH}"
        )

    hsv = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2HSV
    )

    output = image.copy()

    # Red detection.
    red_low = create_mask(
        hsv,
        RED_LOW_LOWER,
        RED_LOW_UPPER
    )

    red_high = create_mask(
        hsv,
        RED_HIGH_LOWER,
        RED_HIGH_UPPER
    )

    red_mask = cv2.bitwise_or(
        red_low,
        red_high
    )

    # Green detection.
    green_mask = create_mask(
        hsv,
        GREEN_LOWER,
        GREEN_UPPER
    )

    # Blue detection.
    blue_mask = create_mask(
        hsv,
        BLUE_LOWER,
        BLUE_UPPER
    )

    red_mask = clean_mask(red_mask)
    green_mask = clean_mask(green_mask)
    blue_mask = clean_mask(blue_mask)

    red_count = detect_objects(
        red_mask,
        "RED",
        output,
        (0, 0, 255)
    )

    green_count = detect_objects(
        green_mask,
        "GREEN",
        output,
        (0, 255, 0)
    )

    blue_count = detect_objects(
        blue_mask,
        "BLUE",
        output,
        (255, 0, 0)
    )

    print("\n===== FINAL SUMMARY =====")
    print("Red regions:", red_count)
    print("Green regions:", green_count)
    print("Blue regions:", blue_count)

    cv2.imwrite(OUTPUT_PATH, output)

    print("\nSaved:", OUTPUT_PATH)

    cv2.imshow(
        "Automou Grouped Obstacles",
        output
    )

    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
