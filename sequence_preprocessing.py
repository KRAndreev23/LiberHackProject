import numpy as np


SEQUENCE_LENGTH = 32
MIN_ACTIVE_FRAMES = 8
HAND_COUNT = 2
LANDMARK_COUNT = 21
COORDINATE_COUNT = 3
HANDEDNESS_FEATURE_COUNT = 3
FEATURES_PER_FRAME = (
    HAND_COUNT * LANDMARK_COUNT * COORDINATE_COUNT
    + HAND_COUNT
    + HAND_COUNT * HANDEDNESS_FEATURE_COUNT
)
PREPROCESSING_VERSION = 1


def extract_frame(result):
    """Convert one MediaPipe result into the arrays used by the recorder."""
    landmarks = np.full(
        (HAND_COUNT, LANDMARK_COUNT, COORDINATE_COUNT),
        np.nan,
        dtype=np.float32,
    )
    hand_presence = np.zeros(HAND_COUNT, dtype=np.bool_)
    handedness = np.full(HAND_COUNT, "", dtype="<U16")

    detected_hands = getattr(result, "hand_landmarks", None) or []
    detected_handedness = getattr(result, "handedness", None) or []

    for hand_index, hand_landmarks in enumerate(detected_hands[:HAND_COUNT]):
        if len(hand_landmarks) != LANDMARK_COUNT:
            raise ValueError("Each detected hand must contain exactly 21 landmarks.")

        for landmark_index, landmark in enumerate(hand_landmarks):
            landmarks[hand_index, landmark_index] = (
                landmark.x,
                landmark.y,
                landmark.z,
            )

        hand_presence[hand_index] = True
        if hand_index < len(detected_handedness):
            categories = detected_handedness[hand_index]
            if categories:
                handedness[hand_index] = str(
                    getattr(categories[0], "category_name", "")
                )[:16]

    return landmarks, hand_presence, handedness


def prepare_sequence(
    landmarks,
    hand_presence,
    handedness=None,
    timestamps_ms=None,
):
    """Resample one full gesture to a fixed-size, time-ordered feature vector."""
    landmarks = np.asarray(landmarks, dtype=np.float32)
    hand_presence = np.asarray(hand_presence, dtype=np.bool_)

    if landmarks.ndim != 4 or landmarks.shape[1:] != (
        HAND_COUNT,
        LANDMARK_COUNT,
        COORDINATE_COUNT,
    ):
        raise ValueError(
            "Landmarks must have shape (frames, 2, 21, 3); "
            "received {}.".format(landmarks.shape)
        )
    if hand_presence.shape != (landmarks.shape[0], HAND_COUNT):
        raise ValueError("Hand-presence data must have shape (frames, 2).")
    if landmarks.shape[0] < 2:
        raise ValueError("A sequence must contain at least two frames.")
    input_frame_count = landmarks.shape[0]

    if handedness is None:
        handedness = np.full(
            (landmarks.shape[0], HAND_COUNT), "", dtype="<U16"
        )
    else:
        handedness = np.asarray(handedness)
        if handedness.shape != (landmarks.shape[0], HAND_COUNT):
            raise ValueError("Handedness data must have shape (frames, 2).")

    active_frame_indices = np.flatnonzero(hand_presence.any(axis=1))
    if active_frame_indices.size == 0:
        raise ValueError("The sequence contains no detected hands.")

    # Remove only leading/trailing empty frames; preserve gaps inside the gesture.
    first_active = int(active_frame_indices[0])
    last_active = int(active_frame_indices[-1]) + 1
    landmarks = landmarks[first_active:last_active]
    hand_presence = hand_presence[first_active:last_active]
    handedness = handedness[first_active:last_active]

    if not np.isfinite(landmarks[hand_presence]).all():
        raise ValueError("Detected-hand coordinates must all be finite.")

    if timestamps_ms is None:
        frame_times = np.arange(landmarks.shape[0], dtype=np.float64)
    else:
        timestamps_ms = np.asarray(timestamps_ms, dtype=np.float64)
        if timestamps_ms.shape != (input_frame_count,):
            raise ValueError("A timestamp is required for every input frame.")
        frame_times = timestamps_ms[first_active:last_active]
        if not np.isfinite(frame_times).all() or np.any(np.diff(frame_times) <= 0):
            raise ValueError("Sequence timestamps must be finite and strictly increasing.")

    if frame_times.size < 2:
        raise ValueError("A sequence must contain at least two active frames.")

    # Encode absent coordinates as zero and add explicit presence/handedness signals.
    coordinate_features = np.nan_to_num(
        landmarks.reshape(landmarks.shape[0], -1),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    presence_features = hand_presence.astype(np.float32)
    handedness_features = np.zeros(
        (landmarks.shape[0], HAND_COUNT * HANDEDNESS_FEATURE_COUNT),
        dtype=np.float32,
    )
    for frame_index in range(landmarks.shape[0]):
        for hand_index in range(HAND_COUNT):
            if not hand_presence[frame_index, hand_index]:
                continue
            value = str(handedness[frame_index, hand_index]).casefold()
            if value == "left":
                category_index = 0
            elif value == "right":
                category_index = 1
            else:
                category_index = 2
            feature_index = hand_index * HANDEDNESS_FEATURE_COUNT + category_index
            handedness_features[frame_index, feature_index] = 1.0

    frame_features = np.concatenate(
        (coordinate_features, presence_features, handedness_features),
        axis=1,
    )

    # Uniformly sample the gesture timeline while retaining the order of movement.
    sample_times = np.linspace(frame_times[0], frame_times[-1], SEQUENCE_LENGTH)
    resampled = np.empty(
        (SEQUENCE_LENGTH, FEATURES_PER_FRAME),
        dtype=np.float32,
    )
    for feature_index in range(FEATURES_PER_FRAME):
        resampled[:, feature_index] = np.interp(
            sample_times,
            frame_times,
            frame_features[:, feature_index],
        )

    duration_seconds = (frame_times[-1] - frame_times[0]) / 1000.0
    return np.concatenate(
        (resampled.reshape(-1), np.asarray([duration_seconds], dtype=np.float32))
    ).astype(np.float32)
