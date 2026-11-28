
import cv2
import time

from camera_test import Camera
from hand_tracker_test import HandTracker


def main():

    camera = Camera()
    tracker = HandTracker()

    try:

        camera.start()

        while True:

            success, frame = camera.read()

            if not success:
                print("Failed to capture image.")
                break

            # Flip camera horizontally
            frame = cv2.flip(frame, 1)

            timestamp_ms = time.perf_counter_ns() // 1_000_000

            frame, result = tracker.track(frame, timestamp_ms)

            cv2.imshow("Bulgarian Sign Language - Hand Tracking", frame)

            # Press Q to exit
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:

        tracker.close()
        camera.stop()


if __name__ == "__main__":
    main()
