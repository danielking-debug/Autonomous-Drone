from pathlib import Path

import cv2
import numpy as np


# ============================================================
# AUTOMOU IMAGE PROCESSING CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_IMAGE = BASE_DIR / "obstacle_scene.png"

OUTPUT_EDGES = BASE_DIR / "obstacle_edges.png"
OUTPUT_CONTOURS = BASE_DIR / "obstacle_contours.png"

GAUSSIAN_KERNEL = (5, 5)

CANNY_LOW_THRESHOLD = 50
CANNY_HIGH_THRESHOLD = 150

MIN_CONTOUR_AREA = 300


# ============================================================
# IMAGE LOADING
# ============================================================

def load_image():

    print("===== AUTOMOU IMAGE PROCESSING =====")

    print("\nLoading camera image...")

    image = cv2.imread(str(INPUT_IMAGE))

    if image is None:
        raise FileNotFoundError(
            f"Could not load image: {INPUT_IMAGE}"
        )

    height, width, channels = image.shape

    print("Image loaded successfully.")
    print("Width:", width)
    print("Height:", height)
    print("Channels:", channels)
    print("Data type:", image.dtype)

    return image


# ============================================================
# GRAYSCALE CONVERSION
# ============================================================

def convert_to_grayscale(image):

    print("\n===== GRAYSCALE CONVERSION =====")

    grayscale = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    print("Grayscale conversion successful.")
    print("Shape:", grayscale.shape)

    return grayscale


# ============================================================
# GAUSSIAN BLUR
# ============================================================

def apply_gaussian_blur(grayscale):

    print("\n===== GAUSSIAN BLUR =====")

    blurred = cv2.GaussianBlur(
        grayscale,
        GAUSSIAN_KERNEL,
        0
    )

    print("Gaussian blur applied.")
    print("Kernel:", GAUSSIAN_KERNEL)

    return blurred


# ============================================================
# CANNY EDGE DETECTION
# ============================================================

def detect_edges(blurred):

    print("\n===== CANNY EDGE DETECTION =====")

    edges = cv2.Canny(
        blurred,
        CANNY_LOW_THRESHOLD,
        CANNY_HIGH_THRESHOLD
    )

    print("Edge detection successful.")
    print("Low threshold:", CANNY_LOW_THRESHOLD)
    print("High threshold:", CANNY_HIGH_THRESHOLD)

    edge_pixels = cv2.countNonZero(edges)

    print("Edge pixels detected:", edge_pixels)

    return edges


# ============================================================
# CONTOUR EXTRACTION
# ============================================================

def extract_contours(edges):

    print("\n===== CONTOUR EXTRACTION =====")

    contours, hierarchy = cv2.findContours(
        edges.copy(),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    print("Raw contours detected:", len(contours))

    # Remove very small contours
    filtered_contours = [
        contour
        for contour in contours
        if cv2.contourArea(contour) >= MIN_CONTOUR_AREA
    ]

    print(
        "Contours after filtering:",
        len(filtered_contours)
    )

    return filtered_contours


# ============================================================
# CONTOUR GEOMETRY
# ============================================================

def calculate_geometry(contours):

    print("\n===== DETECTED SHAPE GEOMETRY =====")

    detected_objects = []

    for index, contour in enumerate(contours, start=1):

        area = cv2.contourArea(contour)

        perimeter = cv2.arcLength(
            contour,
            True
        )

        x, y, width, height = cv2.boundingRect(contour)

        aspect_ratio = (
            width / height
            if height != 0
            else 0
        )

        moments = cv2.moments(contour)

        if moments["m00"] != 0:

            center_x = int(
                moments["m10"] / moments["m00"]
            )

            center_y = int(
                moments["m01"] / moments["m00"]
            )

        else:

            center_x = x + width // 2
            center_y = y + height // 2

        object_data = {
            "id": index,
            "area": area,
            "perimeter": perimeter,
            "x": x,
            "y": y,
            "width": width,
            "height": height,
            "aspect_ratio": aspect_ratio,
            "center_x": center_x,
            "center_y": center_y
        }

        detected_objects.append(object_data)

        print(f"\nShape {index}")
        print("Area:", round(area, 2), "pixels")
        print("Perimeter:", round(perimeter, 2), "pixels")

        print(
            "Bounding box:",
            f"x={x}, y={y}, width={width}, height={height}"
        )

        print("Aspect ratio:", round(aspect_ratio, 3))

        print(
            "Center:",
            f"({center_x}, {center_y})"
        )

    return detected_objects


# ============================================================
# DRAW DETECTION RESULTS
# ============================================================

def draw_detections(image, contours, detected_objects):

    print("\n===== DRAWING DETECTIONS =====")

    output = image.copy()

    # Draw detected contours
    cv2.drawContours(
        output,
        contours,
        -1,
        (0, 255, 255),
        2
    )

    for obj in detected_objects:

        x = obj["x"]
        y = obj["y"]

        width = obj["width"]
        height = obj["height"]

        center_x = obj["center_x"]
        center_y = obj["center_y"]

        # Draw bounding rectangle
        cv2.rectangle(
            output,
            (x, y),
            (x + width, y + height),
            (0, 255, 0),
            2
        )

        # Draw center point
        cv2.circle(
            output,
            (center_x, center_y),
            5,
            (0, 0, 255),
            -1
        )

        # Draw object label
        label = f"Shape {obj['id']}"

        cv2.putText(
            output,
            label,
            (x, max(y - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

    print("Contours and bounding boxes drawn.")

    return output


# ============================================================
# SAVE OUTPUT IMAGES
# ============================================================

def save_results(edges, output):

    print("\n===== SAVING RESULTS =====")

    if not cv2.imwrite(str(OUTPUT_EDGES), edges):
        raise RuntimeError("Could not save edge image.")

    if not cv2.imwrite(str(OUTPUT_CONTOURS), output):
        raise RuntimeError("Could not save contour image.")

    print("Edge image:", OUTPUT_EDGES)
    print("Contour image:", OUTPUT_CONTOURS)


# ============================================================
# DISPLAY RESULTS
# ============================================================

def display_results(edges, output):

    print("\n===== DISPLAYING RESULTS =====")

    cv2.imshow(
        "Automou - Canny Edges",
        edges
    )

    cv2.imshow(
        "Automou - Obstacle Candidates",
        output
    )

    print("Press any key to close the windows.")

    cv2.waitKey(0)

    cv2.destroyAllWindows()


# ============================================================
# MAIN APPLICATION
# ============================================================

def main():

    try:

        # 1. Load image
        image = load_image()

        # 2. Convert to grayscale
        grayscale = convert_to_grayscale(image)

        # 3. Remove image noise
        blurred = apply_gaussian_blur(grayscale)

        # 4. Detect edges
        edges = detect_edges(blurred)

        # 5. Extract contours
        contours = extract_contours(edges)

        # 6. Calculate geometric properties
        detected_objects = calculate_geometry(contours)

        # 7. Draw bounding boxes
        output = draw_detections(
            image,
            contours,
            detected_objects
        )

        # 8. Save results
        save_results(edges, output)

        # 9. Display results
        display_results(edges, output)

        print("\n===== AUTOMOU PROCESSING SUMMARY =====")

        print("Input image:", INPUT_IMAGE.name)

        print(
            "Obstacle candidates:",
            len(detected_objects)
        )

        print("Image processing completed successfully.")

    except Exception as error:

        print("\nIMAGE PROCESSING FAILED:")
        print(error)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
