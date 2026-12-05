import threading
import time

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

DISPLAY_WIDTH = 640
DISPLAY_HEIGHT = 480

WINDOW_NAME = "Automou - Gazebo Camera"


# ============================================================
# GAZEBO IMAGE FORMAT DEFINITIONS
# ============================================================

FORMAT_FIELD = (
    image_pb2.Image.DESCRIPTOR
    .fields_by_name["pixel_format_type"]
)

FORMAT_VALUES = FORMAT_FIELD.enum_type.values_by_name

RGB_INT8 = FORMAT_VALUES["RGB_INT8"].number
RGBA_INT8 = FORMAT_VALUES["RGBA_INT8"].number
BGRA_INT8 = FORMAT_VALUES["BGRA_INT8"].number
BGR_INT8 = FORMAT_VALUES["BGR_INT8"].number


# ============================================================
# CAMERA MONITOR
# ============================================================

class CameraMonitor:

    def __init__(self):

        self.node = gz.transport.Node()

        self.frame = None
        self.frame_count = 0

        self.lock = threading.Lock()

        self.running = True
        self.subscription_active = False

    # --------------------------------------------------------
    # IMAGE CALLBACK
    # --------------------------------------------------------

    def callback(self, message):

        if not self.running:
            return

        try:

            width = message.width
            height = message.height
            stride = message.step
            pixel_format = message.pixel_format_type

            # Determine channel count and OpenCV conversion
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
                print(
                    "Unsupported pixel format:",
                    pixel_format
                )
                return

            # Validate dimensions
            if width <= 0 or height <= 0:
                return

            expected_row_size = width * channels

            if stride == 0:
                stride = expected_row_size

            if stride < expected_row_size:
                print("Invalid image stride:", stride)
                return

            expected_size = stride * height

            image_data = np.frombuffer(
                message.data,
                dtype=np.uint8
            )

            if image_data.size < expected_size:
                print("Incomplete camera image received.")
                return

            # Handle possible row padding
            image_data = image_data[:expected_size]

            image = image_data.reshape(
                height,
                stride
            )

            image = image[:, :expected_row_size]

            image = image.reshape(
                height,
                width,
                channels
            )

            # Convert to OpenCV BGR format
            if conversion is not None:

                image = cv2.cvtColor(
                    image,
                    conversion
                )

            # Store latest camera frame
            with self.lock:

                self.frame = image.copy()
                self.frame_count += 1

        except Exception as error:

            print("Camera callback error:", error)

    # --------------------------------------------------------
    # START CAMERA
    # --------------------------------------------------------

    def start(self):

        print("===== AUTOMOU CAMERA STARTUP =====")

        print("Camera topic:")
        print(TOPIC)

        self.subscription_active = self.node.subscribe(
            image_pb2.Image,
            TOPIC,
            self.callback
        )

        if not self.subscription_active:

            raise RuntimeError(
                "Failed to subscribe to Gazebo camera."
            )

        print("Camera subscription established.")

    # --------------------------------------------------------
    # GET LATEST FRAME
    # --------------------------------------------------------

    def get_frame(self):

        with self.lock:

            if self.frame is None:
                return None

            return self.frame.copy()

    # --------------------------------------------------------
    # GET FRAME COUNT
    # --------------------------------------------------------

    def get_frame_count(self):

        with self.lock:
            return self.frame_count

    # --------------------------------------------------------
    # STOP CAMERA
    # --------------------------------------------------------

    def stop(self):

        print("\n===== STOPPING CAMERA =====")

        self.running = False

        if self.subscription_active:

            self.node.unsubscribe(TOPIC)

            self.subscription_active = False

            time.sleep(0.2)

        print("Camera subscription stopped.")


# ============================================================
# MAIN APPLICATION
# ============================================================

def main():

    camera = CameraMonitor()

    try:

        camera.start()

        print("\nWaiting for camera frames...")

        while True:

            frame = camera.get_frame()

            if frame is None:

                cv2.waitKey(1)
                time.sleep(0.01)
                continue

            # Resize camera image
            resized = cv2.resize(
                frame,
                (DISPLAY_WIDTH, DISPLAY_HEIGHT)
            )

            # Generate grayscale image
            grayscale = cv2.cvtColor(
                resized,
                cv2.COLOR_BGR2GRAY
            )

            # Display colour image
            cv2.imshow(
                "Automou - Gazebo Camera",
                resized
            )

            # Display grayscale image
            cv2.imshow(
                "Automou - Grayscale",
                grayscale
            )

            # Exit when q is pressed
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

    except KeyboardInterrupt:

        print("\nKeyboard interruption received.")

    except Exception as error:

        print("\nCamera application error:", error)

    finally:

        camera.stop()

        cv2.destroyAllWindows()

        print("\n===== CAMERA SESSION SUMMARY =====")

        print(
            "Total frames received:",
            camera.get_frame_count()
        )

        print("Camera application closed.")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
