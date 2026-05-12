from __future__ import annotations

from typing import Any

import numpy as np


HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)

LEFT_HAND_SLICE = slice(0, 63)
RIGHT_HAND_SLICE = slice(63, 126)
LANDMARKS_PER_HAND = 21
COORDS_PER_LANDMARK = 3
EXPECTED_FEATURE_DIM = 126


def normalize_single_hand(hand_flat: np.ndarray) -> np.ndarray:
    hand = hand_flat.reshape(LANDMARKS_PER_HAND, COORDS_PER_LANDMARK).copy()
    valid_mask = ~np.all(np.isclose(hand, 0.0), axis=1)

    if not np.any(valid_mask):
        return hand.reshape(-1)

    wrist = hand[0].copy() if valid_mask[0] else hand[valid_mask][0].copy()
    normalized = np.zeros_like(hand, dtype=np.float32)
    normalized[valid_mask] = hand[valid_mask] - wrist

    distances = np.linalg.norm(normalized[valid_mask, :2], axis=1)
    scale = float(np.max(distances))
    if scale < 1e-6:
        scale = 1.0

    normalized[valid_mask] = normalized[valid_mask] / scale
    return normalized.reshape(-1)


def normalize_frame(frame_vector: np.ndarray) -> np.ndarray:
    if frame_vector.shape[0] != EXPECTED_FEATURE_DIM:
        raise ValueError(
            f"Expected feature_dim={EXPECTED_FEATURE_DIM}, got {frame_vector.shape[0]}"
        )

    left = normalize_single_hand(frame_vector[LEFT_HAND_SLICE])
    right = normalize_single_hand(frame_vector[RIGHT_HAND_SLICE])
    return np.concatenate([left, right], axis=0).astype(np.float32)


def normalize_sequence(sequence: np.ndarray) -> np.ndarray:
    if sequence.ndim != 2:
        raise ValueError(f"Expected sequence with shape [frames, features], got {sequence.shape}")
    return np.asarray([normalize_frame(frame) for frame in sequence], dtype=np.float32)


def build_feature_vector_from_mediapipe_result(result: Any) -> tuple[np.ndarray, int]:
    features = np.zeros((2, LANDMARKS_PER_HAND, COORDS_PER_LANDMARK), dtype=np.float32)
    hand_landmarks_collection = getattr(result, "hand_landmarks", []) or []
    handedness_collection = getattr(result, "handedness", []) or []
    fallback_slot = 0

    for hand_idx, hand_landmarks in enumerate(hand_landmarks_collection):
        handedness_list = (
            handedness_collection[hand_idx]
            if hand_idx < len(handedness_collection)
            else []
        )

        if handedness_list:
            label = handedness_list[0].category_name
            if label == "Left":
                slot = 0
            elif label == "Right":
                slot = 1
            else:
                slot = fallback_slot
                fallback_slot = min(fallback_slot + 1, 1)
        else:
            slot = fallback_slot
            fallback_slot = min(fallback_slot + 1, 1)

        for landmark_idx, landmark in enumerate(hand_landmarks):
            if landmark_idx >= LANDMARKS_PER_HAND:
                break
            features[slot, landmark_idx, 0] = landmark.x
            features[slot, landmark_idx, 1] = landmark.y
            features[slot, landmark_idx, 2] = landmark.z

    return features.reshape(-1), len(hand_landmarks_collection)
