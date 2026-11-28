import cv2
import mediapipe as mp


class HandTracker:

    def __init__(self, model_path=".venv/models/hand_landmarker.task"):

        BaseOptions = mp.tasks.BaseOptions
        HandLandmarker = mp.tasks.vision.HandLandmarker
        HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
        RunningMode = mp.tasks.vision.RunningMode

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=RunningMode.VIDEO,
            num_hands=2
        )

        self.landmarker = HandLandmarker.create_from_options(options)

        self.connections = (
            mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS
        )


    def track(self, frame, timestamp_ms):

        # Convert BGR to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        # Detect hands
        result = self.landmarker.detect_for_video(
            mp_image,
            timestamp_ms
        )

        height, width, _ = frame.shape

        # Draw connections and landmarks
        for hand in result.hand_landmarks:

            for connection in self.connections:

                start = hand[connection.start]
                end = hand[connection.end]

                start_point = (
                    int(start.x * width),
                    int(start.y * height)
                )

                end_point = (
                    int(end.x * width),
                    int(end.y * height)
                )

                cv2.line(
                    frame,
                    start_point,
                    end_point,
                    (0, 255, 0),
                    2
                )

            for landmark in hand:

                x = int(landmark.x * width)
                y = int(landmark.y * height)

                cv2.circle(
                    frame,
                    (x, y),
                    5,
                    (0, 0, 255),
                    -1
                )

        return frame, result

    def close(self):
        self.landmarker.close()
