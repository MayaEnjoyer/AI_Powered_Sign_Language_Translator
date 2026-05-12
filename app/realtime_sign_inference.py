from __future__ import annotations

import argparse
import time
from collections import Counter, deque
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn as nn


PROJECT_ROOT = Path(__file__).resolve().parents[1]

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

UKRAINIAN_LABELS = {
    "bud_laska": "bud_laska",
    "dopomoga": "dopomoga",
    "dyakuyu": "dyakuyu",
    "lyubov": "lyubov",
    "mama": "mama",
    "ni": "ni",
    "privit": "privit",
    "tak": "tak",
    "tato": "tato",
    "ty": "ty",
    "vibach": "vibach",
    "ya": "ya",
}

PROFILE_STAGE_NAMES = (
    "read_ms",
    "prep_ms",
    "mediapipe_ms",
    "feature_ms",
    "frame_norm_ms",
    "infer_ms",
    "post_ms",
    "render_ms",
    "display_ms",
    "loop_ms",
)


class LandmarkGRUClassifier(nn.Module):
    def __init__(
        self,
        input_size: int,
        num_classes: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()

        gru_dropout = dropout if num_layers > 1 else 0.0

        self.input_norm = nn.LayerNorm(input_size)
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=gru_dropout,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_norm(x)
        _, hidden = self.gru(x)

        forward_hidden = hidden[-2]
        backward_hidden = hidden[-1]
        features = torch.cat([forward_hidden, backward_hidden], dim=1)

        features = self.dropout(features)
        return self.classifier(features)


def _normalize_single_hand(hand_flat: np.ndarray) -> np.ndarray:
    hand = hand_flat.reshape(LANDMARKS_PER_HAND, COORDS_PER_LANDMARK).copy()

    if np.allclose(hand, 0.0):
        return hand.reshape(-1)

    wrist = hand[0].copy()
    hand = hand - wrist

    distances = np.linalg.norm(hand[:, :2], axis=1)
    scale = float(np.max(distances))
    if scale < 1e-6:
        scale = 1.0

    hand = hand / scale
    return hand.reshape(-1)


def normalize_frame(frame_vector: np.ndarray) -> np.ndarray:
    if frame_vector.shape[0] != EXPECTED_FEATURE_DIM:
        raise ValueError(
            f"Expected feature_dim={EXPECTED_FEATURE_DIM}, got {frame_vector.shape[0]}"
        )

    left = _normalize_single_hand(frame_vector[LEFT_HAND_SLICE])
    right = _normalize_single_hand(frame_vector[RIGHT_HAND_SLICE])
    return np.concatenate([left, right], axis=0).astype(np.float32)


def resolve_checkpoint_path(user_value: str | None) -> Path:
    if user_value:
        path = Path(user_value)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        return path

    candidates = sorted(
        (PROJECT_ROOT / "models" / "checkpoints").glob("*/best_model.pt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError("Could not find any best_model.pt in models/checkpoints")
    return candidates[0]


def resolve_model_path(user_value: str | None) -> Path:
    if user_value:
        path = Path(user_value)
        if not path.exists():
            raise FileNotFoundError(f"MediaPipe model not found: {path}")
        return path

    candidate = PROJECT_ROOT / "models" / "mediapipe" / "hand_landmarker.task"
    if candidate.exists():
        return candidate

    raise FileNotFoundError(
        "Could not find hand_landmarker.task in project.\n"
        f"Expected: {PROJECT_ROOT / 'models' / 'mediapipe' / 'hand_landmarker.task'}"
    )


def draw_hand_landmarks(
    frame: np.ndarray,
    hand_landmarks: Any,
    handedness_label: str,
    handedness_score: float,
) -> None:
    h, w, _ = frame.shape
    points: list[tuple[int, int]] = []

    for landmark in hand_landmarks:
        px = int(landmark.x * w)
        py = int(landmark.y * h)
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


class RollingProfiler:
    def __init__(self, window_size: int = 120) -> None:
        self.window_size = window_size
        self.data: dict[str, deque[float]] = {
            stage_name: deque(maxlen=window_size)
            for stage_name in PROFILE_STAGE_NAMES
        }

    def update(self, stage_name: str, value_ms: float) -> None:
        if stage_name not in self.data:
            self.data[stage_name] = deque(maxlen=self.window_size)
        self.data[stage_name].append(float(value_ms))

    def avg(self, stage_name: str) -> float | None:
        history = self.data.get(stage_name)
        if not history:
            return None
        return float(sum(history) / len(history))


class RealtimeSignRecognizer:
    def __init__(
        self,
        checkpoint_path: Path,
        model_path: Path,
        camera_index: int = 0,
        confidence_threshold: float = 0.70,
        min_detected_ratio: float = 0.60,
        smoothing_alpha: float = 0.35,
        camera_width: int = 640,
        camera_height: int = 480,
        camera_fps: float = 30.0,
        camera_fourcc: str = "MJPG",
        camera_backend: str = "auto",
        display_width: int = 1280,
        display_height: int = 720,
        device: str = "auto",
        working_sequence_length: int = 16,
        min_frames_before_predict: int = 12,
        inference_stride: int = 1,
        stable_history_size: int = 5,
        stable_min_votes: int = 3,
        no_hand_reset_frames: int = 8,
        profile_window: int = 120,
        profile_print_interval: int = 120,
        sync_cuda_timing: bool = True,
        hide_landmarks: bool = False,
        hide_overlay: bool = False,
        hide_topk: bool = False,
    ) -> None:
        self.checkpoint_path = checkpoint_path
        self.model_path = model_path
        self.camera_index = camera_index
        self.confidence_threshold = confidence_threshold
        self.min_detected_ratio = min_detected_ratio
        self.smoothing_alpha = smoothing_alpha

        self.camera_width = camera_width
        self.camera_height = camera_height
        self.camera_fps = camera_fps
        self.camera_fourcc = camera_fourcc.strip().upper()
        self.camera_backend = camera_backend.strip().lower()

        self.display_width = display_width
        self.display_height = display_height

        self.profile_print_interval = max(1, profile_print_interval)
        self.sync_cuda_timing = sync_cuda_timing
        self.hide_landmarks = hide_landmarks
        self.hide_overlay = hide_overlay
        self.hide_topk = hide_topk

        self.profiler = RollingProfiler(window_size=profile_window)

        self.device = self._resolve_device(device)
        self.checkpoint = torch.load(self.checkpoint_path, map_location=self.device)

        self.training_sequence_length = int(self.checkpoint["sequence_length"])
        self.input_size = int(self.checkpoint["input_size"])
        self.num_classes = int(self.checkpoint["num_classes"])
        self.hidden_size = int(self.checkpoint["hidden_size"])
        self.num_layers = int(self.checkpoint["num_layers"])
        self.dropout = float(self.checkpoint["dropout"])
        self.label_map = self.checkpoint["label_map"]

        self.working_sequence_length = min(
            max(1, working_sequence_length),
            self.training_sequence_length,
        )
        self.min_frames_before_predict = min(
            max(1, min_frames_before_predict),
            self.working_sequence_length,
        )
        self.inference_stride = max(1, inference_stride)
        self.stable_history_size = max(1, stable_history_size)
        self.stable_min_votes = max(1, stable_min_votes)
        self.no_hand_reset_frames = max(1, no_hand_reset_frames)

        self.inverse_label_map = self._invert_label_map(self.label_map)

        self.model = LandmarkGRUClassifier(
            input_size=self.input_size,
            num_classes=self.num_classes,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            dropout=self.dropout,
        ).to(self.device)
        self.model.load_state_dict(self.checkpoint["model_state_dict"])
        self.model.eval()

        self.base_options = mp.tasks.BaseOptions(model_asset_path=str(self.model_path))
        self.options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=self.base_options,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        self.normalized_feature_buffer: deque[np.ndarray] = deque(
            maxlen=self.working_sequence_length
        )
        self.hands_buffer: deque[int] = deque(maxlen=self.working_sequence_length)
        self.smoothed_probs: np.ndarray | None = None

        self.decision_history: deque[tuple[str, float]] = deque(
            maxlen=self.stable_history_size
        )
        self.last_infer_frame_index = -10_000
        self.no_hand_streak = 0

        self.current_best_label = ""
        self.current_best_conf = 0.0
        self.current_top_predictions: list[tuple[str, float]] = []

        self.last_stable_label = ""
        self.last_stable_conf = 0.0

    @staticmethod
    def _resolve_device(device: str) -> torch.device:
        normalized = device.strip().lower()
        if normalized == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if normalized == "cpu":
            return torch.device("cpu")
        if normalized == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA device requested, but CUDA is not available.")
            return torch.device("cuda")
        raise ValueError("device must be one of: auto, cpu, cuda")

    @staticmethod
    def _backend_candidates(backend_name: str) -> list[tuple[str, int | None]]:
        mapping: dict[str, list[tuple[str, int | None]]] = {
            "auto": [
                ("CAP_ANY", None),
                ("CAP_MSMF", cv2.CAP_MSMF),
                ("CAP_DSHOW", cv2.CAP_DSHOW),
            ],
            "any": [
                ("CAP_ANY", None),
            ],
            "msmf": [
                ("CAP_MSMF", cv2.CAP_MSMF),
            ],
            "dshow": [
                ("CAP_DSHOW", cv2.CAP_DSHOW),
            ],
        }

        if backend_name not in mapping:
            raise ValueError("camera_backend must be one of: auto, any, msmf, dshow")

        return mapping[backend_name]

    def _open_camera_with_fallback(self) -> tuple[cv2.VideoCapture, str]:
        last_cap: cv2.VideoCapture | None = None

        for backend_label, backend_value in self._backend_candidates(self.camera_backend):
            if backend_value is None:
                cap = cv2.VideoCapture(self.camera_index)
            else:
                cap = cv2.VideoCapture(self.camera_index, backend_value)

            if cap.isOpened():
                return cap, backend_label

            cap.release()
            last_cap = cap

        if last_cap is None:
            last_cap = cv2.VideoCapture()

        return last_cap, "FAILED"

    @staticmethod
    def _invert_label_map(label_map: dict[str, Any]) -> dict[int, dict[str, Any]]:
        inverse: dict[int, dict[str, Any]] = {}
        for label_id, meta in label_map.items():
            class_index = int(meta["class_index"])
            inverse[class_index] = {
                "label_id": label_id,
                "display_name": meta.get("display_name", label_id),
            }
        return inverse

    def _pretty_name(self, label_id: str) -> str:
        return UKRAINIAN_LABELS.get(label_id, label_id)

    def _sync_device(self) -> None:
        if self.sync_cuda_timing and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _clear_runtime_state(self) -> None:
        self.normalized_feature_buffer.clear()
        self.hands_buffer.clear()
        self.decision_history.clear()
        self.smoothed_probs = None
        self.current_best_label = ""
        self.current_best_conf = 0.0
        self.current_top_predictions = []
        self.last_stable_label = ""
        self.last_stable_conf = 0.0

    def _build_feature_vector(self, result: Any) -> tuple[np.ndarray, int]:
        features = np.zeros((2, 21, 3), dtype=np.float32)
        num_detected_hands = len(result.hand_landmarks)

        fallback_slot = 0
        for hand_idx, hand_landmarks in enumerate(result.hand_landmarks):
            handedness_list = (
                result.handedness[hand_idx]
                if hand_idx < len(result.handedness)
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
                features[slot, landmark_idx, 0] = landmark.x
                features[slot, landmark_idx, 1] = landmark.y
                features[slot, landmark_idx, 2] = landmark.z

        return features.reshape(-1), num_detected_hands

    @torch.inference_mode()
    def _predict_profiled(
        self,
        sequence: np.ndarray,
    ) -> tuple[str, float, list[tuple[str, float]], float, float]:
        self._sync_device()
        infer_start = time.perf_counter()

        x = torch.from_numpy(sequence[None, ...]).to(self.device, dtype=torch.float32)
        logits = self.model(x)
        probs = torch.softmax(logits, dim=1).squeeze(0).detach().cpu().numpy()

        self._sync_device()
        infer_end = time.perf_counter()

        post_start = time.perf_counter()

        if self.smoothed_probs is None:
            self.smoothed_probs = probs
        else:
            self.smoothed_probs = (
                self.smoothing_alpha * probs
                + (1.0 - self.smoothing_alpha) * self.smoothed_probs
            )

        top_indices = np.argsort(self.smoothed_probs)[::-1][:3]
        top_predictions: list[tuple[str, float]] = []

        for idx in top_indices:
            label_id = self.inverse_label_map[int(idx)]["label_id"]
            top_predictions.append((label_id, float(self.smoothed_probs[idx])))

        best_idx = int(top_indices[0])
        best_label_id = self.inverse_label_map[best_idx]["label_id"]
        best_conf = float(self.smoothed_probs[best_idx])

        post_end = time.perf_counter()

        infer_ms = (infer_end - infer_start) * 1000.0
        post_ms = (post_end - post_start) * 1000.0

        return best_label_id, best_conf, top_predictions, infer_ms, post_ms

    def _update_stable_decision(self, label_id: str, confidence: float) -> None:
        if confidence >= self.confidence_threshold:
            self.decision_history.append((label_id, confidence))
        else:
            self.decision_history.append(("", 0.0))

        valid_entries = [(lbl, conf) for lbl, conf in self.decision_history if lbl]
        if not valid_entries:
            return

        counts = Counter(lbl for lbl, _ in valid_entries)
        candidate_label, candidate_votes = counts.most_common(1)[0]
        latest_label = self.decision_history[-1][0]

        if candidate_votes >= self.stable_min_votes and latest_label == candidate_label:
            candidate_confs = [
                conf for lbl, conf in valid_entries if lbl == candidate_label
            ]
            self.last_stable_label = candidate_label
            self.last_stable_conf = float(sum(candidate_confs) / len(candidate_confs))

    def _print_profile_snapshot(self, frame_index: int) -> None:
        loop_ms = self.profiler.avg("loop_ms")
        read_ms = self.profiler.avg("read_ms")
        prep_ms = self.profiler.avg("prep_ms")
        mediapipe_ms = self.profiler.avg("mediapipe_ms")
        feature_ms = self.profiler.avg("feature_ms")
        frame_norm_ms = self.profiler.avg("frame_norm_ms")
        infer_ms = self.profiler.avg("infer_ms")
        post_ms = self.profiler.avg("post_ms")
        render_ms = self.profiler.avg("render_ms")
        display_ms = self.profiler.avg("display_ms")

        proc_fps = 1000.0 / loop_ms if loop_ms and loop_ms > 1e-6 else 0.0
        first_predict_latency_sec = (
            self.min_frames_before_predict / proc_fps if proc_fps > 1e-6 else 0.0
        )
        working_window_latency_sec = (
            self.working_sequence_length / proc_fps if proc_fps > 1e-6 else 0.0
        )

        print("-" * 100)
        print(f"[PROFILE] frame={frame_index}")
        print(
            f"proc_fps={proc_fps:.2f} | first_predict_est={first_predict_latency_sec:.2f}s | "
            f"working_window_est={working_window_latency_sec:.2f}s"
        )
        print(
            f"read={read_ms or 0.0:.2f} ms | prep={prep_ms or 0.0:.2f} ms | "
            f"mediapipe={mediapipe_ms or 0.0:.2f} ms | feature={feature_ms or 0.0:.2f} ms | "
            f"frame_norm={frame_norm_ms or 0.0:.2f} ms"
        )
        print(
            f"infer={infer_ms or 0.0:.2f} ms | post={post_ms or 0.0:.2f} ms | "
            f"render={render_ms or 0.0:.2f} ms | display={display_ms or 0.0:.2f} ms | "
            f"loop={loop_ms or 0.0:.2f} ms"
        )
        print("-" * 100)

    @staticmethod
    def _put_text(
        image: np.ndarray,
        text: str,
        x: int,
        y: int,
        scale: float,
        color: tuple[int, int, int],
        thickness: int = 2,
    ) -> None:
        cv2.putText(
            image,
            text,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            color,
            thickness,
            cv2.LINE_AA,
        )

    def _compose_display_canvas(
        self,
        frame: np.ndarray,
        actual_width: int,
        actual_height: int,
        actual_fps_reported: float,
        last_detected_ratio: float,
    ) -> np.ndarray:
        canvas = np.zeros((self.display_height, self.display_width, 3), dtype=np.uint8)

        panel_width = min(360, max(320, self.display_width // 4))
        panel_width = min(panel_width, self.display_width - 320)
        video_box_x = panel_width
        video_box_y = 0
        video_box_w = self.display_width - panel_width
        video_box_h = self.display_height

        canvas[:, :panel_width] = (28, 28, 28)
        cv2.line(canvas, (panel_width, 0), (panel_width, self.display_height), (70, 70, 70), 2)

        src_h, src_w = frame.shape[:2]
        scale = min(video_box_w / src_w, video_box_h / src_h)
        resized_w = max(1, int(src_w * scale))
        resized_h = max(1, int(src_h * scale))

        interpolation = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
        resized = cv2.resize(frame, (resized_w, resized_h), interpolation=interpolation)

        paste_x = video_box_x + (video_box_w - resized_w) // 2
        paste_y = video_box_y + (video_box_h - resized_h) // 2

        canvas[paste_y:paste_y + resized_h, paste_x:paste_x + resized_w] = resized

        if self.hide_overlay:
            return canvas

        loop_ms_avg = self.profiler.avg("loop_ms")
        proc_fps_avg = 1000.0 / loop_ms_avg if loop_ms_avg and loop_ms_avg > 1e-6 else 0.0
        first_predict_latency_sec = (
            self.min_frames_before_predict / proc_fps_avg if proc_fps_avg > 1e-6 else 0.0
        )
        working_window_latency_sec = (
            self.working_sequence_length / proc_fps_avg if proc_fps_avg > 1e-6 else 0.0
        )

        if self.current_best_label:
            if self.current_best_conf >= self.confidence_threshold:
                prediction_text = f"{self._pretty_name(self.current_best_label)} ({self.current_best_conf:.2f})"
                prediction_color = (0, 255, 0)
            else:
                prediction_text = f"Low confidence ({self.current_best_conf:.2f})"
                prediction_color = (0, 215, 255)
        else:
            if len(self.normalized_feature_buffer) < self.min_frames_before_predict:
                prediction_text = (
                    f"Collecting: {len(self.normalized_feature_buffer)}/"
                    f"{self.min_frames_before_predict}"
                )
            else:
                prediction_text = "Waiting for prediction"
            prediction_color = (220, 220, 220)

        y = 38
        self._put_text(canvas, "Realtime Diagnostics", 18, y, 0.82, (255, 255, 255), 2)
        y += 38

        self._put_text(canvas, "Prediction", 18, y, 0.70, (180, 180, 180), 2)
        y += 30
        self._put_text(canvas, prediction_text, 18, y, 0.72, prediction_color, 2)
        y += 42

        self._put_text(
            canvas,
            f"Stable: {self._pretty_name(self.last_stable_label) if self.last_stable_label else '-'}",
            18,
            y,
            0.72,
            (255, 255, 0),
            2,
        )
        y += 34
        self._put_text(canvas, f"Stable conf: {self.last_stable_conf:.2f}", 18, y, 0.68, (255, 255, 0), 2)
        y += 34
        self._put_text(
            canvas,
            f"Window: {len(self.normalized_feature_buffer)}/{self.working_sequence_length}",
            18,
            y,
            0.68,
            (255, 255, 0),
            2,
        )
        y += 34
        self._put_text(canvas, f"Detected ratio: {last_detected_ratio:.2f}", 18, y, 0.68, (255, 255, 0), 2)
        y += 34
        self._put_text(canvas, f"Device: {self.device}", 18, y, 0.68, (255, 255, 0), 2)
        y += 34
        self._put_text(canvas, f"Camera: {actual_width}x{actual_height} @ {actual_fps_reported:.2f}", 18, y, 0.58, (220, 220, 220), 2)
        y += 42

        self._put_text(canvas, f"Proc FPS(avg): {proc_fps_avg:.1f}", 18, y, 0.72, (0, 255, 255), 2)
        y += 34
        self._put_text(canvas, f"First predict est: {first_predict_latency_sec:.2f}s", 18, y, 0.68, (0, 255, 255), 2)
        y += 34
        self._put_text(canvas, f"Working window est: {working_window_latency_sec:.2f}s", 18, y, 0.68, (0, 255, 255), 2)
        y += 42

        metric_lines = [
            f"read={self.profiler.avg('read_ms') or 0.0:.1f} ms",
            f"prep={self.profiler.avg('prep_ms') or 0.0:.1f} ms",
            f"mp={self.profiler.avg('mediapipe_ms') or 0.0:.1f} ms",
            f"feat={self.profiler.avg('feature_ms') or 0.0:.1f} ms",
            f"frame_norm={self.profiler.avg('frame_norm_ms') or 0.0:.1f} ms",
            f"infer={self.profiler.avg('infer_ms') or 0.0:.1f} ms",
            f"post={self.profiler.avg('post_ms') or 0.0:.1f} ms",
            f"render={self.profiler.avg('render_ms') or 0.0:.1f} ms",
            f"display={self.profiler.avg('display_ms') or 0.0:.1f} ms",
            f"loop={self.profiler.avg('loop_ms') or 0.0:.1f} ms",
        ]

        for line in metric_lines:
            self._put_text(canvas, line, 18, y, 0.57, (180, 255, 180), 2)
            y += 26

        if not self.hide_topk and self.current_top_predictions:
            y += 10
            self._put_text(canvas, "Top predictions", 18, y, 0.66, (200, 200, 200), 2)
            y += 30
            for rank, (label_id, conf) in enumerate(self.current_top_predictions, start=1):
                self._put_text(
                    canvas,
                    f"Top {rank}: {self._pretty_name(label_id)} ({conf:.2f})",
                    18,
                    y,
                    0.58,
                    (200, 255, 200),
                    2,
                )
                y += 26

        self._put_text(
            canvas,
            "Q or ESC to exit",
            18,
            self.display_height - 20,
            0.62,
            (220, 220, 220),
            2,
        )

        return canvas

    def run(self) -> None:
        cap, backend_name = self._open_camera_with_fallback()
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open camera with index {self.camera_index}")

        if self.camera_fourcc:
            fourcc_value = cv2.VideoWriter_fourcc(*self.camera_fourcc)
            cap.set(cv2.CAP_PROP_FOURCC, fourcc_value)

        if self.camera_width > 0:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.camera_width)
        if self.camera_height > 0:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.camera_height)
        if self.camera_fps > 0:
            cap.set(cv2.CAP_PROP_FPS, float(self.camera_fps))

        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass

        actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps_reported = float(cap.get(cv2.CAP_PROP_FPS))

        window_name = "USL Realtime Sign Inference"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, self.display_width, self.display_height)

        app_start = time.perf_counter()
        frame_index = 0
        last_detected_ratio = 0.0

        print("=" * 100)
        print("Realtime sign inference (low-latency build)")
        print("=" * 100)
        print(f"Checkpoint              : {self.checkpoint_path}")
        print(f"MediaPipe model         : {self.model_path}")
        print(f"Device                  : {self.device}")
        print(f"Camera backend          : {backend_name}")
        print(f"Training seq length     : {self.training_sequence_length}")
        print(f"Working seq length      : {self.working_sequence_length}")
        print(f"Min frames to predict   : {self.min_frames_before_predict}")
        print(f"Inference stride        : {self.inference_stride}")
        print(f"Stable history          : {self.stable_history_size}")
        print(f"Stable min votes        : {self.stable_min_votes}")
        print(f"Confidence threshold    : {self.confidence_threshold:.2f}")
        print(f"Min detected ratio      : {self.min_detected_ratio:.2f}")
        print(
            f"Requested camera mode   : {self.camera_width}x{self.camera_height}"
            f"{f' @ {self.camera_fps:.0f} FPS' if self.camera_fps > 0 else ''}"
            f"{f' [{self.camera_fourcc}]' if self.camera_fourcc else ''}"
        )
        print(f"Reported camera mode    : {actual_width}x{actual_height} @ {actual_fps_reported:.2f} FPS")
        print(f"Display canvas          : {self.display_width}x{self.display_height}")
        print("=" * 100)
        print("Controls:")
        print("  Q / ESC -> quit")
        print("=" * 100)

        try:
            with mp.tasks.vision.HandLandmarker.create_from_options(self.options) as landmarker:
                while True:
                    loop_start = time.perf_counter()

                    read_start = time.perf_counter()
                    ok, frame = cap.read()
                    read_end = time.perf_counter()
                    self.profiler.update("read_ms", (read_end - read_start) * 1000.0)

                    if not ok:
                        print("[WARN] Failed to read frame from camera.")
                        break

                    frame_index += 1

                    prep_start = time.perf_counter()
                    frame = cv2.flip(frame, 1)
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    mp_image = mp.Image(
                        image_format=mp.ImageFormat.SRGB,
                        data=rgb_frame,
                    )
                    prep_end = time.perf_counter()
                    self.profiler.update("prep_ms", (prep_end - prep_start) * 1000.0)

                    mediapipe_start = time.perf_counter()
                    timestamp_ms = int((time.perf_counter() - app_start) * 1000)
                    result = landmarker.detect_for_video(mp_image, timestamp_ms)
                    mediapipe_end = time.perf_counter()
                    self.profiler.update("mediapipe_ms", (mediapipe_end - mediapipe_start) * 1000.0)

                    feature_start = time.perf_counter()
                    feature_vector, num_detected_hands = self._build_feature_vector(result)
                    feature_end = time.perf_counter()
                    self.profiler.update("feature_ms", (feature_end - feature_start) * 1000.0)

                    frame_norm_start = time.perf_counter()
                    normalized_frame = normalize_frame(feature_vector)
                    self.normalized_feature_buffer.append(normalized_frame)
                    self.hands_buffer.append(num_detected_hands)
                    frame_norm_end = time.perf_counter()
                    self.profiler.update("frame_norm_ms", (frame_norm_end - frame_norm_start) * 1000.0)

                    if num_detected_hands > 0:
                        self.no_hand_streak = 0
                    else:
                        self.no_hand_streak += 1
                        if self.no_hand_streak >= self.no_hand_reset_frames:
                            self._clear_runtime_state()
                            last_detected_ratio = 0.0

                    can_predict = len(self.normalized_feature_buffer) >= self.min_frames_before_predict
                    stride_ready = (frame_index - self.last_infer_frame_index) >= self.inference_stride

                    if can_predict:
                        detected_ratio = float(np.mean(np.asarray(self.hands_buffer) > 0))
                        last_detected_ratio = detected_ratio

                        if detected_ratio >= self.min_detected_ratio and stride_ready:
                            sequence = np.asarray(
                                self.normalized_feature_buffer,
                                dtype=np.float32,
                            )
                            (
                                best_label_id,
                                best_conf,
                                top_predictions,
                                infer_ms,
                                post_ms,
                            ) = self._predict_profiled(sequence)

                            self.profiler.update("infer_ms", infer_ms)
                            self.profiler.update("post_ms", post_ms)

                            self.last_infer_frame_index = frame_index
                            self.current_best_label = best_label_id
                            self.current_best_conf = best_conf
                            self.current_top_predictions = top_predictions

                            self._update_stable_decision(best_label_id, best_conf)

                    render_start = time.perf_counter()

                    if not self.hide_landmarks:
                        for idx, hand_landmarks in enumerate(result.hand_landmarks):
                            handedness_list = (
                                result.handedness[idx]
                                if idx < len(result.handedness)
                                else []
                            )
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

                    display_frame = self._compose_display_canvas(
                        frame=frame,
                        actual_width=actual_width,
                        actual_height=actual_height,
                        actual_fps_reported=actual_fps_reported,
                        last_detected_ratio=last_detected_ratio,
                    )

                    render_end = time.perf_counter()
                    self.profiler.update("render_ms", (render_end - render_start) * 1000.0)

                    display_start = time.perf_counter()
                    cv2.imshow(window_name, display_frame)
                    key = cv2.waitKey(1) & 0xFF
                    display_end = time.perf_counter()
                    self.profiler.update("display_ms", (display_end - display_start) * 1000.0)

                    loop_end = time.perf_counter()
                    self.profiler.update("loop_ms", (loop_end - loop_start) * 1000.0)

                    if frame_index % self.profile_print_interval == 0:
                        self._print_profile_snapshot(frame_index)

                    if key in (27, ord("q"), ord("Q")):
                        break

        finally:
            cap.release()
            cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Low-latency realtime sign-language inference using MediaPipe + trained PyTorch model."
    )
    parser.add_argument("--checkpoint", default="", help="Path to best_model.pt")
    parser.add_argument("--model-path", default="", help="Path to hand_landmarker.task")
    parser.add_argument("--camera-index", type=int, default=0)

    parser.add_argument("--confidence-threshold", type=float, default=0.70)
    parser.add_argument("--min-detected-ratio", type=float, default=0.60)
    parser.add_argument("--smoothing-alpha", type=float, default=0.35)

    parser.add_argument("--camera-width", type=int, default=640)
    parser.add_argument("--camera-height", type=int, default=480)
    parser.add_argument("--camera-fps", type=float, default=30.0)
    parser.add_argument("--camera-fourcc", default="MJPG", help="Example: MJPG")
    parser.add_argument(
        "--camera-backend",
        choices=["auto", "any", "msmf", "dshow"],
        default="auto",
        help="Camera backend selection on Windows",
    )

    parser.add_argument("--display-width", type=int, default=1280)
    parser.add_argument("--display-height", type=int, default=720)

    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")

    parser.add_argument("--working-sequence-length", type=int, default=16)
    parser.add_argument("--min-frames-before-predict", type=int, default=12)
    parser.add_argument("--inference-stride", type=int, default=1)
    parser.add_argument("--stable-history-size", type=int, default=5)
    parser.add_argument("--stable-min-votes", type=int, default=3)
    parser.add_argument("--no-hand-reset-frames", type=int, default=8)

    parser.add_argument("--profile-window", type=int, default=120)
    parser.add_argument("--profile-print-interval", type=int, default=120)

    parser.add_argument(
        "--no-sync-cuda-timing",
        action="store_true",
        help="Disable torch.cuda.synchronize() around inference timing",
    )
    parser.add_argument("--hide-landmarks", action="store_true")
    parser.add_argument("--hide-overlay", action="store_true")
    parser.add_argument("--hide-topk", action="store_true")

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    checkpoint_path = resolve_checkpoint_path(args.checkpoint)
    model_path = resolve_model_path(args.model_path)

    recognizer = RealtimeSignRecognizer(
        checkpoint_path=checkpoint_path,
        model_path=model_path,
        camera_index=args.camera_index,
        confidence_threshold=args.confidence_threshold,
        min_detected_ratio=args.min_detected_ratio,
        smoothing_alpha=args.smoothing_alpha,
        camera_width=args.camera_width,
        camera_height=args.camera_height,
        camera_fps=args.camera_fps,
        camera_fourcc=args.camera_fourcc,
        camera_backend=args.camera_backend,
        display_width=args.display_width,
        display_height=args.display_height,
        device=args.device,
        working_sequence_length=args.working_sequence_length,
        min_frames_before_predict=args.min_frames_before_predict,
        inference_stride=args.inference_stride,
        stable_history_size=args.stable_history_size,
        stable_min_votes=args.stable_min_votes,
        no_hand_reset_frames=args.no_hand_reset_frames,
        profile_window=args.profile_window,
        profile_print_interval=args.profile_print_interval,
        sync_cuda_timing=not args.no_sync_cuda_timing,
        hide_landmarks=args.hide_landmarks,
        hide_overlay=args.hide_overlay,
        hide_topk=args.hide_topk,
    )
    recognizer.run()


if __name__ == "__main__":
    main()