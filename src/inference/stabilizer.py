from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import dataclass


@dataclass(frozen=True)
class StableDecision:
    label_id: str
    confidence: float
    changed: bool


@dataclass(frozen=True)
class CommitDecision:
    label_id: str
    repetitions: int
    ready: bool


def required_observation_frames(
    window_size: int,
    min_frames: int,
    min_ratio: float,
) -> int:
    if window_size < 1:
        raise ValueError("window_size must be >= 1")
    if min_frames < 1:
        raise ValueError("min_frames must be >= 1")
    if not (0.0 < min_ratio <= 1.0):
        raise ValueError("min_ratio must be within (0.0, 1.0]")

    ratio_frames = int(math.ceil(window_size * min_ratio))
    return min(window_size, max(min_frames, ratio_frames))


class StableDecisionFilter:
    def __init__(
        self,
        history_size: int,
        min_votes: int,
        confidence_threshold: float,
    ) -> None:
        if history_size < 1:
            raise ValueError("history_size must be >= 1")
        if min_votes < 1:
            raise ValueError("min_votes must be >= 1")
        if min_votes > history_size:
            raise ValueError("min_votes cannot be greater than history_size")

        self.history: deque[tuple[str, float]] = deque(maxlen=history_size)
        self.min_votes = min_votes
        self.confidence_threshold = confidence_threshold
        self.label_id = ""
        self.confidence = 0.0

    def clear(self) -> None:
        self.history.clear()
        self.label_id = ""
        self.confidence = 0.0

    def update(self, label_id: str, confidence: float) -> StableDecision | None:
        previous_label = self.label_id

        if confidence >= self.confidence_threshold:
            self.history.append((label_id, confidence))
        else:
            self.history.append(("", 0.0))

        valid_entries = [(lbl, conf) for lbl, conf in self.history if lbl]
        if not valid_entries:
            return None

        counts = Counter(lbl for lbl, _ in valid_entries)
        candidate_label, candidate_votes = counts.most_common(1)[0]
        latest_label = self.history[-1][0]

        if candidate_votes < self.min_votes or latest_label != candidate_label:
            return None

        candidate_confs = [
            conf for lbl, conf in valid_entries if lbl == candidate_label
        ]
        self.label_id = candidate_label
        self.confidence = float(sum(candidate_confs) / len(candidate_confs))

        return StableDecision(
            label_id=self.label_id,
            confidence=self.confidence,
            changed=self.label_id != "" and self.label_id != previous_label,
        )


class StableCommitTracker:
    def __init__(self, min_consecutive: int) -> None:
        if min_consecutive < 1:
            raise ValueError("min_consecutive must be >= 1")

        self.min_consecutive = min_consecutive
        self.label_id = ""
        self.repetitions = 0

    def clear(self) -> None:
        self.label_id = ""
        self.repetitions = 0

    def update(self, label_id: str) -> CommitDecision | None:
        if not label_id:
            self.clear()
            return None

        if label_id == self.label_id:
            self.repetitions += 1
        else:
            self.label_id = label_id
            self.repetitions = 1

        return CommitDecision(
            label_id=self.label_id,
            repetitions=self.repetitions,
            ready=self.repetitions >= self.min_consecutive,
        )
