
import sys


def main():
    import cv2
    import time

    from camera_test import Camera
    from dataset_recorder import DatasetRecorder
    from hand_tracker_test import HandTracker
    from sign_translations import SIGN_TRANSLATIONS
    from sign_recognizer import DEFAULT_MODEL_PATH, SignRecognizer
    from text_to_speech import TextToSpeech

    recognizer = None
    if DEFAULT_MODEL_PATH.is_file():
        recognizer = SignRecognizer()
    else:
        print(
            "No trained sign model found at {}. "
            "Recognition is disabled; record samples and run train_model.py.".format(
                DEFAULT_MODEL_PATH
            )
        )

    camera = Camera()
    tracker = HandTracker()
    recorder = DatasetRecorder()
    speech = TextToSpeech()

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

            if recognizer is not None:
                recognized_sign = recognizer.update(result, timestamp_ms)
                if recognized_sign is not None:
                    bulgarian_text = SIGN_TRANSLATIONS.get(recognized_sign)
                    if bulgarian_text is not None:
                        print(bulgarian_text)
                        speech.speak(bulgarian_text)

            if recorder.is_recording:
                recorder.add_frame(result, timestamp_ms)
                cv2.putText(
                    frame,
                    "Recording: {} ({} frames)".format(
                        recorder.label, recorder.frame_count
                    ),
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                )
            else:
                cv2.putText(
                    frame,
                    "R: start recording | S: save | Q: quit",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2,
                )

            cv2.imshow("Bulgarian Sign Language - Hand Tracking", frame)

            key = cv2.waitKey(1) & 0xFF

            # Enter a label in the terminal to start recording a sequence.
            if key == ord("r") and not recorder.is_recording:
                try:
                    label = input("Sign label to record: ")
                    recorder.start_recording(label)
                    print("Recording '{}'. Press S to save.".format(label.strip()))
                except (EOFError, ValueError) as error:
                    print("Could not start recording: {}".format(error))

            # Save the complete sequence, not individual frames.
            elif key == ord("s") and recorder.is_recording:
                try:
                    saved_path = recorder.stop_recording()
                    print("Saved recording to {}".format(saved_path))
                except (OSError, RuntimeError, ValueError) as error:
                    print("Could not save recording: {}".format(error))

            # Press Q to exit. An active recording is saved during cleanup.
            if key == ord("q"):
                break

    finally:

        if recorder.is_recording:
            try:
                saved_path = recorder.stop_recording()
                print("Saved recording to {}".format(saved_path))
            except (OSError, RuntimeError, ValueError) as error:
                print("Could not save recording: {}".format(error))

        tracker.close()
        camera.stop()
        speech.close()


if __name__ == "__main__":
    if "--recognition" in sys.argv[1:]:
        main()
    else:
        from recorder_ui import run_recorder_ui

        run_recorder_ui()
