from datetime import datetime, timezone
from pathlib import Path
import re

import numpy as np


class DatasetRecorder:
    """Record sequences of MediaPipe hand landmarks as compressed NumPy files."""

    def __init__(self, dataset_dir="dataset"):
        self.dataset_dir = Path(dataset_dir)
        self.is_recording = False
        self.label = None
        self._landmark_frames = []
        self._hand_presence_frames = []
        self._handedness_frames = []
        self._timestamps_ms = []

    def start_recording(self, label):
        """Begin a new multi-frame sample for the given sign label."""
        if self.is_recording:
            raise RuntimeError("A recording is already in progress.")

        if not isinstance(label, str):
            raise ValueError("The sign label must be text.")

        label = label.strip()
        if not re.fullmatch(r"[\w-]+(?: [\w-]+)*", label) or label in {".", ".."}:
            raise ValueError(
                "Use letters, numbers, underscores, hyphens, and spaces in labels."
            )

        self.label = label
        self._landmark_frames = []
        self._hand_presence_frames = []
        self._handedness_frames = []
        self._timestamps_ms = []
        self.is_recording = True

    @property
    def frame_count(self):
        """Return the number of frames in the active sample."""
        return len(self._timestamps_ms)

    def add_frame(self, result, timestamp_ms):
        """Add one tracker result, including frames where no hands were found."""
        if not self.is_recording:
            raise RuntimeError("Start a recording before adding frames.")

        landmarks = np.full((2, 21, 3), np.nan, dtype=np.float32)
        hand_presence = np.zeros(2, dtype=np.bool_)
        handedness = np.full(2, "", dtype="<U16")

        detected_hands = getattr(result, "hand_landmarks", None) or []
        detected_handedness = getattr(result, "handedness", None) or []

        for hand_index, hand_landmarks in enumerate(detected_hands[:2]):
            if len(hand_landmarks) != 21:
                raise ValueError("Each detected hand must contain exactly 21 landmarks.")

            for landmark_index, landmark in enumerate(hand_landmarks):
                landmarks[hand_index, landmark_index] = (
                    landmark.x,
                    landmark.y,
                    landmark.z,
                )

            hand_presence[hand_index] = True
            handedness[hand_index] = self._get_handedness(
                detected_handedness, hand_index
            )

        self._landmark_frames.append(landmarks)
        self._hand_presence_frames.append(hand_presence)
        self._handedness_frames.append(handedness)
        self._timestamps_ms.append(int(timestamp_ms))

    def stop_recording(self):
        """Save the current sequence and return its file path."""
        if not self.is_recording:
            raise RuntimeError("There is no recording in progress.")
        if not self._timestamps_ms:
            raise ValueError("Cannot save a recording without any frames.")

        label_directory = self.dataset_dir / self.label
        label_directory.mkdir(parents=True, exist_ok=True)

        sample_number = 1
        while True:
            sample_id = "sample_{:03d}".format(sample_number)
            output_path = label_directory / (sample_id + ".npz")

            try:
                # Exclusive creation prevents an existing sample from being overwritten.
                with output_path.open("xb") as output_file:
                    np.savez_compressed(
                        output_file,
                        landmarks=np.asarray(self._landmark_frames, dtype=np.float32),
                        hand_presence=np.asarray(
                            self._hand_presence_frames, dtype=np.bool_
                        ),
                        handedness=np.asarray(self._handedness_frames, dtype="<U16"),
                        timestamps_ms=np.asarray(self._timestamps_ms, dtype=np.int64),
                        label=np.asarray(self.label),
                        sample_id=np.asarray(sample_id),
                        created_at_utc=np.asarray(
                            datetime.now(timezone.utc).isoformat()
                        ),
                        coordinate_space=np.asarray("mediapipe_normalized"),
                    )
                break
            except FileExistsError:
                sample_number += 1
            except OSError as error:
                if output_path.exists():
                    output_path.unlink()
                raise RuntimeError(
                    "Could not save recording to {}.".format(output_path)
                ) from error

        self.is_recording = False
        self.label = None
        self._landmark_frames = []
        self._hand_presence_frames = []
        self._handedness_frames = []
        self._timestamps_ms = []
        return output_path

    @staticmethod
    def _get_handedness(detected_handedness, hand_index):
        """Extract the MediaPipe handedness label when one is available."""
        if hand_index >= len(detected_handedness):
            return ""

        categories = detected_handedness[hand_index]
        if not categories:
            return ""

        return str(getattr(categories[0], "category_name", ""))[:16]
