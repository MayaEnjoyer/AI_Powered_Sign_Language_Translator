from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import mediapipe as mp
import torch


HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)


@dataclass
class RuntimeInfo:
    python_version: str
    torch_version: str
    cuda_available: bool
    cuda_device_name: str
    opencv_version: str
    mediapipe_version: str


def collect_runtime_info() -> RuntimeInfo:
    cuda_available = torch.cuda.is_available()
    cuda_device_name = (
        torch.cuda.get_device_name(0) if cuda_available else "Running on CPU"
    )

    return RuntimeInfo(
        python_version=sys.version.split()[0],
        torch_version=torch.__version__,
        cuda_available=cuda_available,
        cuda_device_name=cuda_device_name,
        opencv_version=cv2.__version__,
        mediapipe_version=mp.__version__,
    )


def print_runtime_info(info: RuntimeInfo) -> None:
    print("=" * 70)
    print("AI Powered Sign Language Translator | System Diagnostics")
    print("=" * 70)
    print(f"Python      : {info.python_version}")
    print(f"PyTorch     : {info.torch_version}")
    print(f"CUDA        : {info.cuda_available}")
    print(f"Device      : {info.cuda_device_name}")
    print(f"OpenCV      : {info.opencv_version}")
    print(f"MediaPipe   : {info.mediapipe_version}")
    print("=" * 70)


class HandTrackerDiagnostics:
    def __init__(
        self,
        model_path: Path | str,
        camera_index: int = 0,
        num_hands: int = 2,
        min_hand_detection_confidence: float = 0.5,
        min_hand_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        self.model_path = Path(model_path)
        self.camera_index = camera_index
        self.num_hands = num_hands
        self.min_hand_detection_confidence = min_hand_detection_confidence
        self.min_hand_presence_confidence = min_hand_presence_confidence
        self.min_tracking_confidence = min_tracking_confidence

        if not self.model_path.exists():
            raise FileNotFoundError(
                "Hand Landmarker model was not found.\n"
                f"Expected path: {self.model_path}\n"
                "Download hand_landmarker.task and place it there."
            )

        self.base_options = mp.tasks.BaseOptions(model_asset_path=str(self.model_path))
        self.running_mode = mp.tasks.vision.RunningMode.VIDEO
        self.options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=self.base_options,
            running_mode=self.running_mode,
            num_hands=self.num_hands,
            min_hand_detection_confidence=self.min_hand_detection_confidence,
            min_hand_presence_confidence=self.min_hand_presence_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
        )

    @staticmethod
    def _normalized_to_pixel(x: float, y: float, width: int, height: int) -> tuple[int, int]:
        return int(x * width), int(y * height)

    def _draw_landmarks(
        self,
        frame,
        hand_landmarks: Iterable,
        handedness_label: str,
        handedness_score: float,
    ) -> None:
        h, w, _ = frame.shape
        points: list[tuple[int, int]] = []

        for landmark in hand_landmarks:
            px, py = self._normalized_to_pixel(landmark.x, landmark.y, w, h)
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

    def run(self) -> None:
        cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)

        if not cap.isOpened():
            raise RuntimeError(
                f"Unable to open camera with index {self.camera_index}. "
                "Check whether the webcam is connected and not busy."
            )

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        prev_time = time.perf_counter()
        start_time = time.perf_counter()

        with mp.tasks.vision.HandLandmarker.create_from_options(self.options) as landmarker:
            while True:
                success, frame = cap.read()
                if not success:
                    print("[WARN] Failed to read frame from camera.")
                    break

                frame = cv2.flip(frame, 1)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame,
                )

                timestamp_ms = int((time.perf_counter() - start_time) * 1000)
                result = landmarker.detect_for_video(mp_image, timestamp_ms)

                num_detected_hands = len(result.hand_landmarks)

                for idx, hand_landmarks in enumerate(result.hand_landmarks):
                    handedness_list = result.handedness[idx] if idx < len(result.handedness) else []
                    if handedness_list:
                        top_category = handedness_list[0]
                        handedness_label = top_category.category_name
                        handedness_score = float(top_category.score)
                    else:
                        handedness_label = "Unknown"
                        handedness_score = 0.0

                    self._draw_landmarks(
                        frame=frame,
                        hand_landmarks=hand_landmarks,
                        handedness_label=handedness_label,
                        handedness_score=handedness_score,
                    )

                current_time = time.perf_counter()
                fps = 1.0 / max(current_time - prev_time, 1e-6)
                prev_time = current_time

                device_text = (
                    f"CUDA: {torch.cuda.get_device_name(0)}"
                    if torch.cuda.is_available()
                    else "CUDA: OFF"
                )

                cv2.putText(
                    frame,
                    f"FPS: {fps:.1f}",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (255, 255, 0),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    frame,
                    f"Hands: {num_detected_hands}",
                    (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (255, 255, 0),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    frame,
                    device_text,
                    (20, 105),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 0),
                    2,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    frame,
                    "Press ESC or Q to exit",
                    (20, 140),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (200, 200, 200),
                    2,
                    cv2.LINE_AA,
                )

                cv2.imshow("USL Diagnostics - Hand Tracking", frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    break

        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    info = collect_runtime_info()
    print_runtime_info(info)

    model_path = Path(r"M:\AI_Models\hand_landmarker.task")

    diagnostics = HandTrackerDiagnostics(
        model_path=model_path,
        camera_index=0,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    diagnostics.run()


if __name__ == "__main__":
    main()
