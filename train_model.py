from collections import Counter
from math import ceil
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from sequence_preprocessing import (
    MIN_ACTIVE_FRAMES,
    PREPROCESSING_VERSION,
    SEQUENCE_LENGTH,
    prepare_sequence,
)


PROJECT_DIRECTORY = Path(__file__).resolve().parent
DEFAULT_DATASET_DIRECTORY = PROJECT_DIRECTORY / "dataset"
DEFAULT_MODEL_PATH = PROJECT_DIRECTORY / "models" / "sign_model.joblib"
TEST_FRACTION = 0.25
RANDOM_STATE = 42


def load_recordings(dataset_directory):
    """Load one feature vector and label per recording, without splitting frames."""
    dataset_directory = Path(dataset_directory)
    recording_paths = sorted(dataset_directory.rglob("*.npz"))
    if not recording_paths:
        raise ValueError(
            "No .npz recordings were found in {}.".format(dataset_directory)
        )

    features = []
    labels = []
    source_paths = []
    required_keys = {
        "landmarks",
        "hand_presence",
        "handedness",
        "timestamps_ms",
        "label",
    }

    for recording_path in recording_paths:
        try:
            with np.load(recording_path, allow_pickle=False) as recording:
                missing_keys = required_keys.difference(recording.files)
                if missing_keys:
                    raise ValueError(
                        "Recording is missing required arrays: {}.".format(
                            ", ".join(sorted(missing_keys))
                        )
                    )

                label_array = recording["label"]
                if label_array.shape != ():
                    raise ValueError("The label must be stored as a scalar.")
                label = str(label_array.item()).strip()
                if not label:
                    raise ValueError("The label is empty.")
                if recording_path.parent.name != label:
                    raise ValueError(
                        "Folder label {!r} does not match stored label {!r}.".format(
                            recording_path.parent.name, label
                        )
                    )

                feature_vector = prepare_sequence(
                    recording["landmarks"],
                    recording["hand_presence"],
                    recording["handedness"],
                    recording["timestamps_ms"],
                )
                active_frames = int(recording["hand_presence"].any(axis=1).sum())
                if active_frames < MIN_ACTIVE_FRAMES:
                    raise ValueError(
                        "Only {} hand-present frames; at least {} are required.".format(
                            active_frames, MIN_ACTIVE_FRAMES
                        )
                    )
        except (OSError, KeyError, ValueError) as error:
            raise ValueError(
                "Could not use recording {}: {}".format(recording_path, error)
            ) from error

        features.append(feature_vector)
        labels.append(label)
        source_paths.append(recording_path)

    return np.asarray(features, dtype=np.float32), np.asarray(labels), source_paths


def train_model(
    dataset_directory=DEFAULT_DATASET_DIRECTORY,
    model_path=DEFAULT_MODEL_PATH,
):
    """Train and evaluate a classifier using separate recording files."""
    features, labels, source_paths = load_recordings(dataset_directory)
    label_counts = Counter(labels.tolist())

    if len(label_counts) < 2:
        raise ValueError(
            "At least two different sign labels are required; found {}.".format(
                ", ".join(sorted(label_counts))
            )
        )

    labels_with_too_few_recordings = sorted(
        label for label, count in label_counts.items() if count < 2
    )
    if labels_with_too_few_recordings:
        raise ValueError(
            "Need at least two separate recordings per label to keep training "
            "and testing recordings separate. Too few recordings for: {}. "
            "Current counts: {}.".format(
                ", ".join(labels_with_too_few_recordings),
                dict(sorted(label_counts.items())),
            )
        )

    # Guarantee at least one recording of every label in both sets.
    test_count = min(
        max(len(label_counts), ceil(len(labels) * TEST_FRACTION)),
        len(labels) - len(label_counts),
    )
    train_features, test_features, train_labels, test_labels, train_paths, test_paths = (
        train_test_split(
            features,
            labels,
            source_paths,
            test_size=test_count,
            random_state=RANDOM_STATE,
            stratify=labels,
        )
    )

    classifier = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    classifier.fit(train_features, train_labels)

    predicted_labels = classifier.predict(test_features)
    accuracy = accuracy_score(test_labels, predicted_labels)
    report = classification_report(
        test_labels,
        predicted_labels,
        labels=classifier.classes_,
        target_names=[str(label) for label in classifier.classes_],
        zero_division=0,
    )

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": classifier,
            "sequence_length": SEQUENCE_LENGTH,
            "preprocessing_version": PREPROCESSING_VERSION,
            "minimum_active_frames": MIN_ACTIVE_FRAMES,
            "confidence_threshold": 0.70,
        },
        model_path,
    )

    print("Recordings used: {}".format(len(source_paths)))
    print("Training recordings: {}".format(len(train_paths)))
    print("Testing recordings: {}".format(len(test_paths)))
    print("Accuracy: {:.3f}".format(accuracy))
    print(report)
    print("Saved model to {}".format(model_path))
    return model_path


if __name__ == "__main__":
    train_model()
