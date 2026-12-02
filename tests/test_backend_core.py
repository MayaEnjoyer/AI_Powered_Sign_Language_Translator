from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from app.prepare_landmark_dataset import resample_sequence
from src.core.labels import display_label
from src.inference.landmarks import (
    EXPECTED_FEATURE_DIM,
    build_feature_vector_from_mediapipe_result,
    normalize_frame,
)
from src.inference.stabilizer import (
    StableCommitTracker,
    StableDecisionFilter,
    required_observation_frames,
)
from src.models.landmark_gru import LandmarkGRUClassifier


def test_display_label_returns_ukrainian_text() -> None:
    assert display_label("privit") == "Привіт"
    assert display_label("vitau") == "Вітаю"
    assert display_label("mene_zvati") == "Мене звати"
    assert display_label("programnogo_zabezpecenna") == "Програмного забезпечення"
    assert display_label("u") == "И"
    assert display_label("unknown_sign") == "unknown_sign"


def test_normalize_frame_keeps_empty_hands_zeroed() -> None:
    frame = np.zeros(EXPECTED_FEATURE_DIM, dtype=np.float32)
    normalized = normalize_frame(frame)
    assert normalized.dtype == np.float32
    np.testing.assert_array_equal(normalized, frame)


def test_normalize_frame_is_wrist_relative_and_scaled() -> None:
    frame = np.zeros(EXPECTED_FEATURE_DIM, dtype=np.float32)
    left = frame[:63].reshape(21, 3)
    left[0] = [10.0, 10.0, 0.0]
    left[1] = [12.0, 10.0, 0.0]
    left[2] = [10.0, 14.0, 0.0]

    normalized = normalize_frame(frame)
    normalized_left = normalized[:63].reshape(21, 3)

    np.testing.assert_allclose(normalized_left[0], [0.0, 0.0, 0.0])
    np.testing.assert_allclose(normalized_left[1], [0.5, 0.0, 0.0])
    np.testing.assert_allclose(normalized_left[2], [0.0, 1.0, 0.0])


def test_resample_sequence_preserves_target_shape_and_endpoints() -> None:
    frames = np.arange(50 * 2, dtype=np.float32).reshape(50, 2)

    resized = resample_sequence(frames, target_frames=40)

    assert resized.shape == (40, 2)
    np.testing.assert_allclose(resized[0], frames[0])
    np.testing.assert_allclose(resized[-1], frames[-1])


def test_mediapipe_result_feature_builder_uses_handedness_slots() -> None:
    landmarks = [
        SimpleNamespace(x=0.1, y=0.2, z=0.3)
        for _ in range(21)
    ]
    result = SimpleNamespace(
        hand_landmarks=[landmarks],
        handedness=[[SimpleNamespace(category_name="Right", score=0.99)]],
    )

    feature_vector, num_hands = build_feature_vector_from_mediapipe_result(result)

    assert num_hands == 1
    assert feature_vector.shape == (EXPECTED_FEATURE_DIM,)
    np.testing.assert_allclose(feature_vector[:63], 0.0)
    np.testing.assert_allclose(feature_vector[63:66], [0.1, 0.2, 0.3])


def test_stable_decision_filter_requires_votes_and_latest_match() -> None:
    stabilizer = StableDecisionFilter(
        history_size=4,
        min_votes=2,
        confidence_threshold=0.7,
    )

    assert stabilizer.update("privit", 0.95) is None
    assert stabilizer.update("tak", 0.95) is None

    decision = stabilizer.update("privit", 0.90)

    assert decision is not None
    assert decision.changed is True
    assert decision.label_id == "privit"
    assert decision.confidence == pytest.approx(0.925)


def test_required_observation_frames_match_runtime_windows() -> None:
    required = required_observation_frames(
        window_size=12,
        min_frames=8,
        min_ratio=0.67,
    )
    commit_required = required_observation_frames(
        window_size=12,
        min_frames=required,
        min_ratio=1.00,
    )

    assert required == 9
    assert commit_required == 12


def test_stable_commit_tracker_requires_repeated_stable_label() -> None:
    tracker = StableCommitTracker(min_consecutive=2)

    first = tracker.update("privit")
    second = tracker.update("privit")
    switched = tracker.update("tak")

    assert first is not None
    assert first.ready is False
    assert first.repetitions == 1

    assert second is not None
    assert second.ready is True
    assert second.repetitions == 2

    assert switched is not None
    assert switched.ready is False
    assert switched.repetitions == 1


def test_landmark_gru_classifier_output_shape() -> None:
    model = LandmarkGRUClassifier(
        input_size=EXPECTED_FEATURE_DIM,
        num_classes=12,
        hidden_size=16,
        num_layers=1,
        dropout=0.0,
    )
    x = torch.zeros((2, 16, EXPECTED_FEATURE_DIM), dtype=torch.float32)

    logits = model(x)

    assert logits.shape == (2, 12)
