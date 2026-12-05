import threading
import time
from pathlib import Path

import cv2
import numpy as np
import gz.transport
from gz.msgs import image_pb2


# ============================================================
# AUTOMOU CAMERA CONFIGURATION
# ============================================================

TOPIC = (
    "/world/automou_obstacles/model/x500_mono_cam_0/"
    "link/camera_link/sensor/imager/image"
)

OUTPUT_FILE = (
    Path(__file__).resolve().parent
    / "obstacle_scene.png"
)

CAPTURE_TIMEOUT = 15


# ============================================================
# IMAGE FORMAT DEFINITIONS
# ============================================================

FORMAT_VALUES = (
    image_pb2.Image.DESCRIPTOR
    .fields_by_name["pixel_format_type"]
    .enum_type.values_by_name
)

RGB_INT8 = FORMAT_VALUES["RGB_INT8"].number
BGR_INT8 = FORMAT_VALUES["BGR_INT8"].number
RGBA_INT8 = FORMAT_VALUES["RGBA_INT8"].number
BGRA_INT8 = FORMAT_VALUES["BGRA_INT8"].number


# ============================================================
# CAMERA CAPTURE
# ============================================================

class CameraCapture:

    def __init__(self):

        self.node = gz.transport.Node()

        self.frame = None
        self.lock = threading.Lock()
        self.frame_received = threading.Event()

        self.subscription_active = False

    def callback(self, message):

        try:

            width = message.width
            height = message.height
            stride = message.step
            pixel_format = message.pixel_format_type

            # Determine image format
            if pixel_format == RGB_INT8:
                channels = 3
                conversion = cv2.COLOR_RGB2BGR

            elif pixel_format == BGR_INT8:
                channels = 3
                conversion = None

            elif pixel_format == RGBA_INT8:
                channels = 4
                conversion = cv2.COLOR_RGBA2BGR

            elif pixel_format == BGRA_INT8:
                channels = 4
                conversion = cv2.COLOR_BGRA2BGR

            else:
                print("Unsupported image format:", pixel_format)
                return

            if width <= 0 or height <= 0:
                return

            row_size = width * channels

            if stride == 0:
                stride = row_size

            if stride < row_size:
                print("Invalid image stride.")
                return

            expected_size = stride * height

            data = np.frombuffer(
                message.data,
                dtype=np.uint8
            )

            if data.size < expected_size:
                print("Incomplete image received.")
                return

            data = data[:expected_size]

            image = data.reshape(height, stride)
            image = image[:, :row_size]
            image = image.reshape(height, width, channels)

            # Convert to OpenCV BGR format
            if conversion is not None:
                image = cv2.cvtColor(image, conversion)

            with self.lock:
                self.frame = image.copy()

            self.frame_received.set()

        except Exception as error:

            print("Image callback error:", error)

    def start(self):

        self.subscription_active = self.node.subscribe(
            image_pb2.Image,
            TOPIC,
            self.callback
        )

        if not self.subscription_active:
            raise RuntimeError(
                "Could not subscribe to Gazebo camera."
            )

        print("Camera subscription established.")

    def capture(self):

        print("Waiting for camera image...")

        received = self.frame_received.wait(
            timeout=CAPTURE_TIMEOUT
        )

        if not received:
            raise TimeoutError(
                "No camera image received within timeout."
            )

        with self.lock:
            return self.frame.copy()

    def stop(self):

        if self.subscription_active:

            self.node.unsubscribe(TOPIC)
            self.subscription_active = False

            time.sleep(0.2)

            print("Camera subscription stopped.")


# ============================================================
# MAIN
# ============================================================

def main():

    camera = CameraCapture()

    try:

        print("===== AUTOMOU OBSTACLE IMAGE CAPTURE =====")

        print("Camera topic:")
        print(TOPIC)

        camera.start()

        image = camera.capture()

        height, width, channels = image.shape

        print("\n===== IMAGE INFORMATION =====")
        print("Width:", width)
        print("Height:", height)
        print("Channels:", channels)
        print("Data type:", image.dtype)

        # Save image
        success = cv2.imwrite(
            str(OUTPUT_FILE),
            image
        )

        if not success:
            raise RuntimeError("Failed to save camera image.")

        print("\n===== CAPTURE SUCCESSFUL =====")
        print("Saved image:", OUTPUT_FILE)

        # Display captured image
        cv2.imshow(
            "Automou - Captured Obstacle Scene",
            image
        )

        print("\nPress any key to close the image window.")

        cv2.waitKey(0)
        cv2.destroyAllWindows()

    except Exception as error:

        print("\nCAPTURE FAILED:", error)

    finally:

        camera.stop()
        cv2.destroyAllWindows()

        print("\nCamera capture application closed.")


if __name__ == "__main__":
    main()
