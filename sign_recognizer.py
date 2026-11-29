from pathlib import Path

import joblib
import numpy as np

from sequence_preprocessing import (
    MIN_ACTIVE_FRAMES,
    PREPROCESSING_VERSION,
    SEQUENCE_LENGTH,
    extract_frame,
    prepare_sequence,
)


PROJECT_DIRECTORY = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = PROJECT_DIRECTORY / "models" / "sign_model.joblib"
NO_HAND_GAP_FRAMES = 5
MAX_SEQUENCE_FRAMES = 300


class SignRecognizer:
    """Recognize completed hand sequences using a previously trained model."""

    def __init__(
        self,
        model_path=DEFAULT_MODEL_PATH,
        confidence_threshold=None,
        no_hand_gap_frames=NO_HAND_GAP_FRAMES,
        max_sequence_frames=MAX_SEQUENCE_FRAMES,
    ):
        model_path = Path(model_path)
        if not model_path.is_file():
            raise FileNotFoundError(
                "Trained sign model not found at {}. Run train_model.py first.".format(
                    model_path
                )
            )

        saved_model = joblib.load(model_path)
        if not isinstance(saved_model, dict) or "model" not in saved_model:
            raise ValueError("The model file does not contain a supported model bundle.")
        if saved_model.get("preprocessing_version") != PREPROCESSING_VERSION:
            raise ValueError("The model uses an incompatible preprocessing version.")
        if saved_model.get("sequence_length") != SEQUENCE_LENGTH:
            raise ValueError("The model uses an incompatible sequence length.")

        self.model = saved_model["model"]
        if not hasattr(self.model, "predict_proba"):
            raise ValueError("The saved classifier must support confidence scores.")

        if confidence_threshold is None:
            confidence_threshold = saved_model.get("confidence_threshold", 0.70)
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("Confidence threshold must be between 0 and 1.")
        if no_hand_gap_frames < 1:
            raise ValueError("no_hand_gap_frames must be at least 1.")
        if max_sequence_frames < MIN_ACTIVE_FRAMES:
            raise ValueError(
                "max_sequence_frames must be at least {}.".format(MIN_ACTIVE_FRAMES)
            )

        self.confidence_threshold = confidence_threshold
        self.no_hand_gap_frames = no_hand_gap_frames
        self.max_sequence_frames = max_sequence_frames
        self._frames = []
        self._no_hand_frame_count = 0
        self._discard_until_release = False

    def update(self, result, timestamp_ms):
        """Consume one HandTracker result and return a label only once per gesture."""
        landmarks, hand_presence, handedness = extract_frame(result)

        if hand_presence.any():
            if self._discard_until_release:
                self._no_hand_frame_count = 0
                return None

            self._frames.append(
                (landmarks, hand_presence, handedness, int(timestamp_ms))
            )
            self._no_hand_frame_count = 0
            if len(self._frames) > self.max_sequence_frames:
                # Ignore an overlong gesture until hands leave the frame.
                self._frames.clear()
                self._discard_until_release = True
            return None

        if self._discard_until_release:
            self._no_hand_frame_count += 1
            if self._no_hand_frame_count >= self.no_hand_gap_frames:
                self._reset_sequence()
            return None

        if not self._frames:
            return None

        self._frames.append(
            (landmarks, hand_presence, handedness, int(timestamp_ms))
        )
        self._no_hand_frame_count += 1
        if self._no_hand_frame_count < self.no_hand_gap_frames:
            return None

        try:
            return self._predict_completed_sequence()
        finally:
            # A completed or rejected sequence cannot trigger another output.
            self._reset_sequence()

    def _predict_completed_sequence(self):
        active_frame_count = sum(
            int(frame[1].any()) for frame in self._frames
        )
        if active_frame_count < MIN_ACTIVE_FRAMES:
            return None

        landmarks = np.asarray([frame[0] for frame in self._frames])
        hand_presence = np.asarray([frame[1] for frame in self._frames])
        handedness = np.asarray([frame[2] for frame in self._frames])
        timestamps_ms = np.asarray([frame[3] for frame in self._frames])

        features = prepare_sequence(
            landmarks,
            hand_presence,
            handedness,
            timestamps_ms,
        )
        probabilities = self.model.predict_proba(features.reshape(1, -1))[0]
        best_index = int(np.argmax(probabilities))
        confidence = float(probabilities[best_index])
        if confidence < self.confidence_threshold:
            return None

        return str(self.model.classes_[best_index])

    def _reset_sequence(self):
        self._frames.clear()
        self._no_hand_frame_count = 0
        self._discard_until_release = False
