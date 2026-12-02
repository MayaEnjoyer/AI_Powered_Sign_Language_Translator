from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path
from typing import Iterable

import cv2
import mediapipe as mp
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.labels import display_label


HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)


def validate_label_id(label_id: str) -> str:
    label_id = label_id.strip().lower()
    if not re.fullmatch(r"[a-z0-9_]+", label_id):
        raise ValueError(
            "label_id must contain only ASCII lowercase letters, digits, and underscores. "
            "Examples: privit, dyakuyu, bud_laska, tak, ni"
        )
    return label_id


def resolve_model_path(user_value: str | None) -> Path:
    if user_value:
        path = Path(user_value)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")
        return path

    preferred_ascii_path = Path(r"C:\AI_Models\hand_landmarker.task")
    if preferred_ascii_path.exists():
        return preferred_ascii_path

    project_root = Path(__file__).resolve().parents[1]
    fallback_project_path = project_root / "models" / "mediapipe" / "hand_landmarker.task"
    if fallback_project_path.exists():
        return fallback_project_path

    raise FileNotFoundError(
        "Could not find hand_landmarker.task.\n"
        "Expected one of these paths:\n"
        f"1) {preferred_ascii_path}\n"
        f"2) {fallback_project_path}"
    )


def draw_hand_landmarks(
    frame: np.ndarray,
    hand_landmarks: Iterable,
    handedness_label: str,
    handedness_score: float,
) -> None:
    height, width, _ = frame.shape
    points: list[tuple[int, int]] = []

    for landmark in hand_landmarks:
        px = int(landmark.x * width)
        py = int(landmark.y * height)
        points.append((px, py))

    for start_idx, end_idx in HAND_CONNECTIONS:
        x1, y1 = points[start_idx]
        x2, y2 = points[end_idx]
        cv2.line(frame, (x1, y1), (x2, y2), (0, 200, 255), 2, cv2.LINE_AA)

    for px, py in points:
        cv2.circle(frame, (px, py), 4, (0, 255, 0), -1, cv2.LINE_AA)

    wrist_x, wrist_y = points[0]
    cv2.putText(
        frame,
        f"{handedness_label} ({handedness_score:.2f})",
        (wrist_x, max(30, wrist_y - 12)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (50, 255, 50),
        2,
        cv2.LINE_AA,
    )


class LandmarkDatasetCollector:
    def __init__(
        self,
        label_id: str,
        display_name: str,
        model_path: Path,
        camera_index: int,
        frames_per_sample: int,
        samples_target: int,
        countdown_seconds: int,
        output_root: Path,
    ) -> None:
        self.label_id = validate_label_id(label_id)
        raw_display_name = display_name.strip() if display_name else None
        self.display_name = display_label(self.label_id, raw_display_name)
        self.model_path = model_path
        self.camera_index = camera_index
        self.frames_per_sample = frames_per_sample
        self.samples_target = samples_target
        self.countdown_seconds = countdown_seconds
        self.output_root = output_root

        self.label_dir = self.output_root / self.label_id
        self.label_dir.mkdir(parents=True, exist_ok=True)

        self.manifest_path = self.output_root / "manifest.csv"
        self.session_dir = self.label_dir / f"session_{time.strftime('%Y%m%d_%H%M%S')}"
        self.session_dir.mkdir(parents=True, exist_ok=True)

        self.base_options = mp.tasks.BaseOptions(model_asset_path=str(self.model_path))
        self.options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=self.base_options,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def _get_next_sample_index(self) -> int:
        existing = sorted(self.label_dir.glob("sample_*.npz"))
        if not existing:
            return 1

        max_index = 0
        for path in existing:
            stem = path.stem
            parts = stem.split("_")
            if len(parts) == 2 and parts[1].isdigit():
                max_index = max(max_index, int(parts[1]))
        return max_index + 1

    def _build_feature_vector(self, result) -> tuple[np.ndarray, int]:
        """
        Output shape: (126,)
        Layout:
          left hand  -> 21 landmarks * 3 coords = 63
          right hand -> 21 landmarks * 3 coords = 63
        Missing hand = zeros
        """
        features = np.zeros((2, 21, 3), dtype=np.float32)
        num_detected_hands = len(result.hand_landmarks)

        fallback_slot = 0
        for hand_idx, hand_landmarks in enumerate(result.hand_landmarks):
            handedness_list = result.handedness[hand_idx] if hand_idx < len(result.handedness) else []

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
                features[slot, landmark_idx, 0] = landmark.x
                features[slot, landmark_idx, 1] = landmark.y
                features[slot, landmark_idx, 2] = landmark.z

        return features.reshape(-1), num_detected_hands

    def _append_manifest_row(self, row: dict[str, str | int | float]) -> None:
        file_exists = self.manifest_path.exists()
        with self.manifest_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "sample_id",
                    "label_id",
                    "display_name",
                    "frames",
                    "detected_frame_ratio",
                    "npz_path",
                    "session_dir",
                    "created_at",
                ],
            )
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)

    def _save_sample(
        self,
        frame_vectors: list[np.ndarray],
        hands_per_frame: list[int],
        sample_index: int,
    ) -> Path:
        sample_id = f"sample_{sample_index:04d}"
        sample_path = self.label_dir / f"{sample_id}.npz"

        frames_array = np.asarray(frame_vectors, dtype=np.float32)
        hands_array = np.asarray(hands_per_frame, dtype=np.int32)

        detected_frame_ratio = float(np.mean(hands_array > 0)) if len(hands_array) > 0 else 0.0

        metadata = {
            "sample_id": sample_id,
            "label_id": self.label_id,
            "display_name": self.display_name,
            "frames": int(len(frame_vectors)),
            "feature_dim": int(frames_array.shape[1]) if frames_array.ndim == 2 else 0,
            "detected_frame_ratio": detected_frame_ratio,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }

        np.savez_compressed(
            sample_path,
            frames=frames_array,
            hands_per_frame=hands_array,
            metadata_json=json.dumps(metadata, ensure_ascii=False),
        )

        self._append_manifest_row(
            {
                "sample_id": sample_id,
                "label_id": self.label_id,
                "display_name": self.display_name,
                "frames": metadata["frames"],
                "detected_frame_ratio": f"{detected_frame_ratio:.4f}",
                "npz_path": str(sample_path.relative_to(self.output_root.parent)).replace("\\", "/"),
                "session_dir": str(self.session_dir.relative_to(self.output_root.parent)).replace("\\", "/"),
                "created_at": metadata["created_at"],
            }
        )

        return sample_path

    def run(self) -> None:
        cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            raise RuntimeError(
                f"Unable to open camera with index {self.camera_index}. "
                "Check whether the webcam is connected and not used by another application."
            )

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        state = "idle"  # idle | countdown | recording
        countdown_start = 0.0
        app_start = time.perf_counter()
        prev_time = time.perf_counter()

        sample_index = self._get_next_sample_index()
        collected_count = len(list(self.label_dir.glob("sample_*.npz")))

        current_vectors: list[np.ndarray] = []
        current_hands_per_frame: list[int] = []

        print("=" * 80)
        print("Landmark Dataset Collector")
        print("=" * 80)
        print(f"Label ID       : {self.label_id}")
        print(f"Display name   : {self.display_name}")
        print(f"Model path     : {self.model_path}")
        print(f"Output root    : {self.output_root}")
        print(f"Label dir      : {self.label_dir}")
        print(f"Frames/sample  : {self.frames_per_sample}")
        print(f"Target samples : {self.samples_target}")
        print("=" * 80)
        print("Controls:")
        print("  SPACE  -> start new sample")
        print("  X      -> cancel current countdown/recording")
        print("  Q / ESC-> quit")
        print("=" * 80)

        with mp.tasks.vision.HandLandmarker.create_from_options(self.options) as landmarker:
            while True:
                success, frame = cap.read()
                if not success:
                    print("[WARN] Failed to read frame from camera.")
                    break

                frame = cv2.flip(frame, 1)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                timestamp_ms = int((time.perf_counter() - app_start) * 1000)
                result = landmarker.detect_for_video(mp_image, timestamp_ms)

                feature_vector, num_detected_hands = self._build_feature_vector(result)

                for idx, hand_landmarks in enumerate(result.hand_landmarks):
                    handedness_list = result.handedness[idx] if idx < len(result.handedness) else []
                    if handedness_list:
                        top_category = handedness_list[0]
                        handedness_label = top_category.category_name
                        handedness_score = float(top_category.score)
                    else:
                        handedness_label = "Unknown"
                        handedness_score = 0.0

                    draw_hand_landmarks(
                        frame=frame,
                        hand_landmarks=hand_landmarks,
                        handedness_label=handedness_label,
                        handedness_score=handedness_score,
                    )

                if state == "countdown":
                    elapsed = time.perf_counter() - countdown_start
                    remaining = max(0, self.countdown_seconds - int(elapsed))

                    cv2.putText(
                        frame,
                        f"Get ready: {remaining}",
                        (420, 120),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.8,
                        (0, 255, 255),
                        4,
                        cv2.LINE_AA,
                    )

                    if elapsed >= self.countdown_seconds:
                        state = "recording"
                        current_vectors = []
                        current_hands_per_frame = []

                elif state == "recording":
                    current_vectors.append(feature_vector)
                    current_hands_per_frame.append(num_detected_hands)

                    if len(current_vectors) >= self.frames_per_sample:
                        saved_path = self._save_sample(
                            frame_vectors=current_vectors,
                            hands_per_frame=current_hands_per_frame,
                            sample_index=sample_index,
                        )
                        detected_ratio = float(np.mean(np.asarray(current_hands_per_frame) > 0))
                        print(
                            f"[OK] Saved {saved_path.name} | "
                            f"frames={len(current_vectors)} | "
                            f"detected_ratio={detected_ratio:.2f}"
                        )

                        sample_index += 1
                        collected_count += 1
                        current_vectors = []
                        current_hands_per_frame = []
                        state = "idle"

                current_time = time.perf_counter()
                fps = 1.0 / max(current_time - prev_time, 1e-6)
                prev_time = current_time

                status_color = {
                    "idle": (180, 180, 180),
                    "countdown": (0, 255, 255),
                    "recording": (0, 0, 255),
                }[state]

                cv2.putText(
                    frame,
                    f"Label: {self.label_id}",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (255, 255, 0),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    frame,
                    f"Collected: {collected_count}/{self.samples_target}",
                    (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (255, 255, 0),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    frame,
                    f"State: {state}",
                    (20, 105),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    status_color,
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    frame,
                    f"Frame buffer: {len(current_vectors)}/{self.frames_per_sample}",
                    (20, 140),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 0),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    frame,
                    f"Hands now: {num_detected_hands}",
                    (20, 175),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 0),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    frame,
                    f"FPS: {fps:.1f}",
                    (20, 210),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 0),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    frame,
                    "SPACE=start  X=cancel  Q=quit",
                    (20, 245),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (220, 220, 220),
                    2,
                    cv2.LINE_AA,
                )

                cv2.imshow("USL Dataset Collector", frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    break
                if key == ord(" "):
                    if state == "idle" and collected_count < self.samples_target:
                        state = "countdown"
                        countdown_start = time.perf_counter()
                    elif collected_count >= self.samples_target:
                        print("[INFO] Target number of samples already reached.")
                if key in (ord("x"), ord("X")):
                    if state in {"countdown", "recording"}:
                        state = "idle"
                        current_vectors = []
                        current_hands_per_frame = []
                        print("[INFO] Current countdown/recording cancelled.")

        cap.release()
        cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect hand-landmark sequences for isolated sign-language gestures."
    )
    parser.add_argument(
        "--label",
        required=True,
        help="ASCII label id, e.g. privit, dyakuyu, tak, ni",
    )
    parser.add_argument(
        "--display-name",
        default="",
        help='Human-readable label name, e.g. "Привіт" or "Дякую"',
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=40,
        help="Number of frames per sample",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=30,
        help="Number of samples to collect for this label",
    )
    parser.add_argument(
        "--countdown",
        type=int,
        default=3,
        help="Countdown in seconds before recording starts",
    )
    parser.add_argument(
        "--camera-index",
        type=int,
        default=0,
        help="OpenCV camera index",
    )
    parser.add_argument(
        "--model-path",
        default="",
        help="Path to hand_landmarker.task. If omitted, the script tries common locations.",
    )
    parser.add_argument(
        "--output-root",
        default=str(PROJECT_ROOT / "data" / "raw" / "landmarks"),
        help="Root directory for collected landmark dataset",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    model_path = resolve_model_path(args.model_path)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    collector = LandmarkDatasetCollector(
        label_id=args.label,
        display_name=args.display_name,
        model_path=model_path,
        camera_index=args.camera_index,
        frames_per_sample=args.frames,
        samples_target=args.samples,
        countdown_seconds=args.countdown,
        output_root=output_root,
    )
    collector.run()


if __name__ == "__main__":
    main()
