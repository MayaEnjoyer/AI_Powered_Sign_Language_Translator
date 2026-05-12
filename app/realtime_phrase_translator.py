from __future__ import annotations

import argparse
import asyncio
import queue
import threading
import time
import uuid
from collections import Counter, deque
from pathlib import Path
from typing import Any

import cv2
import edge_tts
import mediapipe as mp
import numpy as np
import pygame
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFont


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
    "bud_laska": "Будь ласка",
    "dopomoga": "Допомога",
    "dyakuyu": "Дякую",
    "lyubov": "Любов",
    "mama": "Мама",
    "ni": "Ні",
    "privit": "Привіт",
    "tak": "Так",
    "tato": "Тато",
    "ty": "Ти",
    "vibach": "Вибач",
    "ya": "Я",
}

FONT_CANDIDATES = [
    PROJECT_ROOT / "assets" / "fonts" / "segoeui.ttf",
    PROJECT_ROOT / "assets" / "fonts" / "arial.ttf",
    PROJECT_ROOT / "assets" / "fonts" / "tahoma.ttf",
    Path(r"C:\Windows\Fonts\segoeui.ttf"),
    Path(r"C:\Windows\Fonts\arial.ttf"),
    Path(r"C:\Windows\Fonts\tahoma.ttf"),
]

_FONT_CACHE: dict[tuple[str, int], ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}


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


def resolve_font_path(user_value: str | None) -> Path | None:
    if user_value:
        path = Path(user_value)
        if not path.exists():
            raise FileNotFoundError(f"Font not found: {path}")
        return path

    for candidate in FONT_CANDIDATES:
        if candidate.exists():
            return candidate

    return None


def get_font(font_path: Path | None, font_size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    cache_key = (str(font_path) if font_path else "default", font_size)
    if cache_key in _FONT_CACHE:
        return _FONT_CACHE[cache_key]

    if font_path is not None:
        font = ImageFont.truetype(str(font_path), font_size)
    else:
        font = ImageFont.load_default()

    _FONT_CACHE[cache_key] = font
    return font


def render_unicode_texts(
    frame: np.ndarray,
    items: list[dict[str, Any]],
    font_path: Path | None,
) -> np.ndarray:
    pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)

    for item in items:
        text = item["text"]
        x, y = item["xy"]
        size = item["font_size"]
        fill = item["fill"]
        shadow = item.get("shadow", True)

        font = get_font(font_path, size)

        if shadow:
            draw.text((x + 2, y + 2), text, font=font, fill=(0, 0, 0))

        draw.text((x, y), text, font=font, fill=fill)

    return cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)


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


class SpeechWorker:
    def __init__(
        self,
        enabled: bool = True,
        voice: str = "uk-UA-PolinaNeural",
        rate: str = "-10%",
        volume: str = "+0%",
        pitch: str = "+0Hz",
        cooldown_seconds: float = 1.5,
    ) -> None:
        self.enabled = enabled
        self.voice = voice
        self.rate = rate
        self.volume = volume
        self.pitch = pitch
        self.cooldown_seconds = cooldown_seconds

        self.queue: queue.Queue[str | None] = queue.Queue()
        self.stop_event = threading.Event()
        self.last_text = ""
        self.last_time = 0.0
        self.thread: threading.Thread | None = None

        self.temp_dir = PROJECT_ROOT / "logs" / "tts_cache"
        self.temp_dir.mkdir(parents=True, exist_ok=True)

        self.pygame_ready = False
        if self.enabled:
            try:
                pygame.mixer.init()
                self.pygame_ready = True
            except Exception as exc:
                print(f"[WARN] Failed to initialize pygame audio: {exc}")

        if self.enabled and self.pygame_ready:
            self.thread = threading.Thread(target=self._worker_loop, daemon=True)
            self.thread.start()

    async def _generate_audio(self, text: str, out_path: Path) -> None:
        communicate = edge_tts.Communicate(
            text=text,
            voice=self.voice,
            rate=self.rate,
            volume=self.volume,
            pitch=self.pitch,
        )
        await communicate.save(str(out_path))

    def _play_file(self, path: Path) -> None:
        pygame.mixer.music.load(str(path))
        pygame.mixer.music.play()

        while pygame.mixer.music.get_busy() and not self.stop_event.is_set():
            time.sleep(0.05)

        pygame.mixer.music.stop()
        if hasattr(pygame.mixer.music, "unload"):
            try:
                pygame.mixer.music.unload()
            except Exception:
                pass

    def _worker_loop(self) -> None:
        while not self.stop_event.is_set():
            try:
                item = self.queue.get(timeout=0.1)
            except queue.Empty:
                continue

            if item is None:
                break

            audio_path = self.temp_dir / f"{uuid.uuid4().hex}.mp3"

            try:
                asyncio.run(self._generate_audio(item, audio_path))
                self._play_file(audio_path)
            except Exception as exc:
                print(f"[WARN] Edge TTS playback failed: {exc}")
            finally:
                try:
                    if audio_path.exists():
                        audio_path.unlink()
                except Exception:
                    pass

    def speak(self, text: str) -> None:
        if not self.enabled or not self.pygame_ready or not text:
            return

        now = time.monotonic()
        if text == self.last_text and (now - self.last_time) < self.cooldown_seconds:
            return

        self.last_text = text
        self.last_time = now
        self.queue.put(text)

    def close(self) -> None:
        if not self.enabled:
            return

        self.stop_event.set()
        self.queue.put(None)

        if self.thread is not None:
            self.thread.join(timeout=1.5)

        try:
            pygame.mixer.quit()
        except Exception:
            pass


class RealtimePhraseTranslator:
    def __init__(
        self,
        checkpoint_path: Path,
        model_path: Path,
        font_path: Path | None,
        camera_index: int = 0,
        confidence_threshold: float = 0.65,
        min_detected_ratio: float = 0.60,
        smoothing_alpha: float = 0.25,
        camera_width: int = 640,
        camera_height: int = 480,
        camera_fps: float = 30.0,
        camera_fourcc: str = "MJPG",
        camera_backend: str = "auto",
        process_width: int = 448,
        process_height: int = 336,
        display_width: int = 1280,
        display_height: int = 720,
        panel_refresh_ms: int = 120,
        device: str = "auto",
        working_sequence_length: int = 16,
        min_frames_before_predict: int = 12,
        inference_stride: int = 1,
        stable_history_size: int = 4,
        stable_min_votes: int = 2,
        no_hand_reset_frames: int = 8,
        add_same_word_cooldown: float = 0.8,
        enable_tts: bool = True,
        tts_cooldown_seconds: float = 1.5,
        tts_voice: str = "uk-UA-PolinaNeural",
        tts_rate: str = "-10%",
        tts_volume: str = "+0%",
        tts_pitch: str = "+0Hz",
    ) -> None:
        self.checkpoint_path = checkpoint_path
        self.model_path = model_path
        self.font_path = font_path
        self.camera_index = camera_index

        self.confidence_threshold = confidence_threshold
        self.min_detected_ratio = min_detected_ratio
        self.smoothing_alpha = smoothing_alpha

        self.camera_width = camera_width
        self.camera_height = camera_height
        self.camera_fps = camera_fps
        self.camera_fourcc = camera_fourcc.strip().upper()
        self.camera_backend = camera_backend.strip().lower()

        self.process_width = process_width
        self.process_height = process_height

        self.display_width = display_width
        self.display_height = display_height
        self.panel_refresh_ms = max(30, panel_refresh_ms)

        self.add_same_word_cooldown = max(0.0, add_same_word_cooldown)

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

        self.loop_times_ms: deque[float] = deque(maxlen=120)

        self.phrase_words: list[str] = []
        self.status_message = "Покажіть жест"
        self.status_until = 0.0
        self.last_added_label = ""
        self.last_added_time = 0.0

        self._cached_panel: np.ndarray | None = None
        self._cached_panel_signature: tuple[Any, ...] | None = None
        self._last_panel_render_ms = 0.0

        self.speech_worker = SpeechWorker(
            enabled=enable_tts,
            voice=tts_voice,
            rate=tts_rate,
            volume=tts_volume,
            pitch=tts_pitch,
            cooldown_seconds=tts_cooldown_seconds,
        )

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
        self.last_infer_frame_index = -10_000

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
    def _predict(self, sequence: np.ndarray) -> tuple[str, float, list[tuple[str, float]]]:
        x = torch.from_numpy(sequence[None, ...]).to(self.device, dtype=torch.float32)

        logits = self.model(x)
        probs = torch.softmax(logits, dim=1).squeeze(0).detach().cpu().numpy()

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

        return best_label_id, best_conf, top_predictions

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

    def _set_status(self, message: str, seconds: float = 1.3) -> None:
        self.status_message = message
        self.status_until = time.monotonic() + seconds

    def _phrase_text(self) -> str:
        return " ".join(self.phrase_words) if self.phrase_words else "—"

    def _wrap_phrase(self, text: str, max_chars: int = 28) -> list[str]:
        if text == "—":
            return [text]

        words = text.split()
        if not words:
            return ["—"]

        lines: list[str] = []
        current = words[0]

        for word in words[1:]:
            candidate = f"{current} {word}"
            if len(candidate) <= max_chars:
                current = candidate
            else:
                lines.append(current)
                current = word

        lines.append(current)
        return lines[:4]

    def _try_add_current_word(self) -> None:
        if not self.last_stable_label:
            self._set_status("Немає стабільного жесту для додавання")
            return

        word = self._pretty_name(self.last_stable_label)
        now = time.monotonic()

        if (
            self.last_stable_label == self.last_added_label
            and (now - self.last_added_time) < self.add_same_word_cooldown
        ):
            self._set_status("Занадто швидке повторне додавання")
            return

        self.phrase_words.append(word)
        self.last_added_label = self.last_stable_label
        self.last_added_time = now
        self._set_status(f"Додано: {word}")

    def _remove_last_word(self) -> None:
        if not self.phrase_words:
            self._set_status("Фраза порожня")
            return

        removed = self.phrase_words.pop()
        self._set_status(f"Видалено: {removed}")

    def _clear_phrase(self) -> None:
        if not self.phrase_words:
            self._set_status("Фраза вже порожня")
            return

        self.phrase_words.clear()
        self._set_status("Фразу очищено")

    def _speak_phrase(self) -> None:
        if not self.phrase_words:
            self._set_status("Фраза порожня")
            return

        phrase = " ".join(self.phrase_words)
        self.speech_worker.speak(phrase)
        self._set_status("Фразу озвучено")

    def _build_panel_signature(
        self,
        actual_width: int,
        actual_height: int,
        actual_fps_reported: float,
        last_detected_ratio: float,
        num_detected_hands: int,
        proc_fps_avg: float,
        first_predict_latency_sec: float,
        working_window_latency_sec: float,
    ) -> tuple[Any, ...]:
        return (
            self.current_best_label,
            round(self.current_best_conf, 2),
            self.last_stable_label,
            round(self.last_stable_conf, 2),
            len(self.normalized_feature_buffer),
            round(last_detected_ratio, 2),
            num_detected_hands,
            tuple(self.phrase_words),
            self.status_message,
            round(proc_fps_avg, 1),
            round(first_predict_latency_sec, 2),
            round(working_window_latency_sec, 2),
            tuple((lbl, round(conf, 2)) for lbl, conf in self.current_top_predictions[:3]),
        )

    def _render_panel(
        self,
        panel_width: int,
        panel_height: int,
        actual_width: int,
        actual_height: int,
        actual_fps_reported: float,
        last_detected_ratio: float,
        num_detected_hands: int,
        proc_fps_avg: float,
        first_predict_latency_sec: float,
        working_window_latency_sec: float,
    ) -> np.ndarray:
        panel = np.zeros((panel_height, panel_width, 3), dtype=np.uint8)
        panel[:, :] = (28, 28, 28)

        if self.current_best_label:
            if self.current_best_conf >= self.confidence_threshold:
                prediction_text = f"{self._pretty_name(self.current_best_label)} ({self.current_best_conf:.2f})"
                prediction_color = (0, 255, 0)
            else:
                prediction_text = f"Низька впевненість ({self.current_best_conf:.2f})"
                prediction_color = (255, 215, 0)
        else:
            if len(self.normalized_feature_buffer) < self.min_frames_before_predict:
                prediction_text = (
                    f"Збираю кадри: {len(self.normalized_feature_buffer)}/"
                    f"{self.min_frames_before_predict}"
                )
            else:
                prediction_text = "Очікую стабільний прогноз"
            prediction_color = (220, 220, 220)

        text_items: list[dict[str, Any]] = [
            {
                "text": "USL Phrase Translator",
                "xy": (18, 18),
                "font_size": 28,
                "fill": (255, 255, 255),
            },
            {
                "text": "Prediction",
                "xy": (18, 60),
                "font_size": 20,
                "fill": (180, 180, 180),
            },
            {
                "text": prediction_text,
                "xy": (18, 88),
                "font_size": 24,
                "fill": prediction_color,
            },
            {
                "text": f"Стабільне: {self._pretty_name(self.last_stable_label) if self.last_stable_label else '-'}",
                "xy": (18, 132),
                "font_size": 20,
                "fill": (0, 255, 255),
            },
            {
                "text": f"Stable conf: {self.last_stable_conf:.2f}",
                "xy": (18, 162),
                "font_size": 20,
                "fill": (0, 255, 255),
            },
            {
                "text": f"Window: {len(self.normalized_feature_buffer)}/{self.working_sequence_length}",
                "xy": (18, 196),
                "font_size": 18,
                "fill": (255, 255, 0),
            },
            {
                "text": f"Detected ratio: {last_detected_ratio:.2f}",
                "xy": (18, 224),
                "font_size": 18,
                "fill": (255, 255, 0),
            },
            {
                "text": f"Hands now: {num_detected_hands}",
                "xy": (18, 252),
                "font_size": 18,
                "fill": (255, 255, 0),
            },
            {
                "text": f"Device: {self.device}",
                "xy": (18, 280),
                "font_size": 18,
                "fill": (255, 255, 0),
            },
            {
                "text": f"Camera: {actual_width}x{actual_height} @ {actual_fps_reported:.2f}",
                "xy": (18, 308),
                "font_size": 16,
                "fill": (220, 220, 220),
            },
            {
                "text": f"Proc FPS(avg): {proc_fps_avg:.1f}",
                "xy": (18, 342),
                "font_size": 20,
                "fill": (0, 255, 255),
            },
            {
                "text": f"First predict est: {first_predict_latency_sec:.2f}s",
                "xy": (18, 372),
                "font_size": 18,
                "fill": (0, 255, 255),
            },
            {
                "text": f"Working window est: {working_window_latency_sec:.2f}s",
                "xy": (18, 400),
                "font_size": 18,
                "fill": (0, 255, 255),
            },
            {
                "text": f"Статус: {self.status_message}",
                "xy": (18, 432),
                "font_size": 18,
                "fill": (255, 220, 120),
            },
            {
                "text": "Фраза:",
                "xy": (18, 466),
                "font_size": 20,
                "fill": (180, 180, 180),
            },
        ]

        phrase_lines = self._wrap_phrase(self._phrase_text())
        phrase_y = 494
        for line in phrase_lines:
            text_items.append(
                {
                    "text": line,
                    "xy": (18, phrase_y),
                    "font_size": 22,
                    "fill": (255, 255, 255),
                }
            )
            phrase_y += 30

        controls_y = min(phrase_y + 14, panel_height - 110)
        text_items.extend(
            [
                {
                    "text": "SPACE=add  BACKSPACE=remove",
                    "xy": (18, controls_y),
                    "font_size": 16,
                    "fill": (220, 220, 220),
                },
                {
                    "text": "C=clear  ENTER=speak phrase",
                    "xy": (18, controls_y + 24),
                    "font_size": 16,
                    "fill": (220, 220, 220),
                },
                {
                    "text": "Q / ESC -> вихід",
                    "xy": (18, panel_height - 36),
                    "font_size": 18,
                    "fill": (230, 230, 230),
                },
            ]
        )

        top_y = min(controls_y + 58, panel_height - 110)
        for rank, (label_id, conf) in enumerate(self.current_top_predictions, start=1):
            text_items.append(
                {
                    "text": f"Top {rank}: {self._pretty_name(label_id)} ({conf:.2f})",
                    "xy": (18, top_y),
                    "font_size": 16,
                    "fill": (180, 255, 180),
                }
            )
            top_y += 24

        return render_unicode_texts(panel, text_items, self.font_path)

    def _get_panel_image(
        self,
        panel_width: int,
        panel_height: int,
        actual_width: int,
        actual_height: int,
        actual_fps_reported: float,
        last_detected_ratio: float,
        num_detected_hands: int,
        proc_fps_avg: float,
        first_predict_latency_sec: float,
        working_window_latency_sec: float,
    ) -> np.ndarray:
        now_ms = time.monotonic() * 1000.0
        signature = self._build_panel_signature(
            actual_width=actual_width,
            actual_height=actual_height,
            actual_fps_reported=actual_fps_reported,
            last_detected_ratio=last_detected_ratio,
            num_detected_hands=num_detected_hands,
            proc_fps_avg=proc_fps_avg,
            first_predict_latency_sec=first_predict_latency_sec,
            working_window_latency_sec=working_window_latency_sec,
        )

        should_refresh = (
            self._cached_panel is None
            or self._cached_panel_signature is None
            or (
                self._cached_panel_signature != signature
                and (now_ms - self._last_panel_render_ms) >= self.panel_refresh_ms
            )
        )

        if should_refresh:
            self._cached_panel = self._render_panel(
                panel_width=panel_width,
                panel_height=panel_height,
                actual_width=actual_width,
                actual_height=actual_height,
                actual_fps_reported=actual_fps_reported,
                last_detected_ratio=last_detected_ratio,
                num_detected_hands=num_detected_hands,
                proc_fps_avg=proc_fps_avg,
                first_predict_latency_sec=first_predict_latency_sec,
                working_window_latency_sec=working_window_latency_sec,
            )
            self._cached_panel_signature = signature
            self._last_panel_render_ms = now_ms

        return self._cached_panel.copy()

    def _compose_display_canvas(
        self,
        frame: np.ndarray,
        actual_width: int,
        actual_height: int,
        actual_fps_reported: float,
        last_detected_ratio: float,
        num_detected_hands: int,
    ) -> np.ndarray:
        canvas = np.zeros((self.display_height, self.display_width, 3), dtype=np.uint8)

        panel_width = min(460, max(380, self.display_width // 3))
        panel_width = min(panel_width, self.display_width - 320)
        video_box_x = panel_width
        video_box_y = 0
        video_box_w = self.display_width - panel_width
        video_box_h = self.display_height

        avg_loop_ms = float(sum(self.loop_times_ms) / len(self.loop_times_ms)) if self.loop_times_ms else 0.0
        proc_fps_avg = 1000.0 / avg_loop_ms if avg_loop_ms > 1e-6 else 0.0
        first_predict_latency_sec = (
            self.min_frames_before_predict / proc_fps_avg if proc_fps_avg > 1e-6 else 0.0
        )
        working_window_latency_sec = (
            self.working_sequence_length / proc_fps_avg if proc_fps_avg > 1e-6 else 0.0
        )

        panel = self._get_panel_image(
            panel_width=panel_width,
            panel_height=self.display_height,
            actual_width=actual_width,
            actual_height=actual_height,
            actual_fps_reported=actual_fps_reported,
            last_detected_ratio=last_detected_ratio,
            num_detected_hands=num_detected_hands,
            proc_fps_avg=proc_fps_avg,
            first_predict_latency_sec=first_predict_latency_sec,
            working_window_latency_sec=working_window_latency_sec,
        )
        canvas[:, :panel_width] = panel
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

        window_name = "USL Realtime Phrase Translator"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, self.display_width, self.display_height)

        app_start = time.perf_counter()
        frame_index = 0
        last_detected_ratio = 0.0

        print("=" * 100)
        print("Realtime phrase translator (optimized low-latency build)")
        print("=" * 100)
        print(f"Checkpoint              : {self.checkpoint_path}")
        print(f"MediaPipe model         : {self.model_path}")
        print(f"Font path               : {self.font_path}")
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
        print(f"Process resolution      : {self.process_width}x{self.process_height}")
        print(f"Display canvas          : {self.display_width}x{self.display_height}")
        print(f"Panel refresh           : {self.panel_refresh_ms} ms")
        print("=" * 100)
        print("Controls:")
        print("  SPACE      -> add current stable word to phrase")
        print("  BACKSPACE  -> remove last word")
        print("  C          -> clear phrase")
        print("  ENTER      -> speak whole phrase")
        print("  Q / ESC    -> quit")
        print("=" * 100)

        try:
            with mp.tasks.vision.HandLandmarker.create_from_options(self.options) as landmarker:
                while True:
                    loop_start = time.perf_counter()

                    ok, frame = cap.read()
                    if not ok:
                        print("[WARN] Failed to read frame from camera.")
                        break

                    frame_index += 1

                    frame = cv2.flip(frame, 1)

                    process_frame = frame
                    if (
                        self.process_width > 0
                        and self.process_height > 0
                        and (frame.shape[1] != self.process_width or frame.shape[0] != self.process_height)
                    ):
                        process_frame = cv2.resize(
                            frame,
                            (self.process_width, self.process_height),
                            interpolation=cv2.INTER_AREA,
                        )

                    rgb_frame = cv2.cvtColor(process_frame, cv2.COLOR_BGR2RGB)

                    mp_image = mp.Image(
                        image_format=mp.ImageFormat.SRGB,
                        data=rgb_frame,
                    )

                    timestamp_ms = int((time.perf_counter() - app_start) * 1000)
                    result = landmarker.detect_for_video(mp_image, timestamp_ms)

                    feature_vector, num_detected_hands = self._build_feature_vector(result)
                    normalized_frame = normalize_frame(feature_vector)

                    self.normalized_feature_buffer.append(normalized_frame)
                    self.hands_buffer.append(num_detected_hands)

                    if num_detected_hands > 0:
                        self.no_hand_streak = 0
                    else:
                        self.no_hand_streak += 1
                        if self.no_hand_streak >= self.no_hand_reset_frames:
                            self._clear_runtime_state()
                            last_detected_ratio = 0.0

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

                    can_predict = len(self.normalized_feature_buffer) >= self.min_frames_before_predict
                    if can_predict:
                        detected_ratio = float(np.mean(np.asarray(self.hands_buffer) > 0))
                        last_detected_ratio = detected_ratio

                        if detected_ratio >= self.min_detected_ratio:
                            if (frame_index - self.last_infer_frame_index) >= self.inference_stride:
                                sequence = np.asarray(self.normalized_feature_buffer, dtype=np.float32)
                                best_label_id, best_conf, top_predictions = self._predict(sequence)

                                self.last_infer_frame_index = frame_index
                                self.current_best_label = best_label_id
                                self.current_best_conf = best_conf
                                self.current_top_predictions = top_predictions

                                self._update_stable_decision(best_label_id, best_conf)

                    if time.monotonic() > self.status_until:
                        self.status_message = "Готово"

                    display_frame = self._compose_display_canvas(
                        frame=frame,
                        actual_width=actual_width,
                        actual_height=actual_height,
                        actual_fps_reported=actual_fps_reported,
                        last_detected_ratio=last_detected_ratio,
                        num_detected_hands=num_detected_hands,
                    )

                    cv2.imshow(window_name, display_frame)

                    key = cv2.waitKey(1) & 0xFF
                    if key in (27, ord("q"), ord("Q")):
                        break
                    if key == 32:
                        self._try_add_current_word()
                    elif key == 8:
                        self._remove_last_word()
                    elif key in (ord("c"), ord("C")):
                        self._clear_phrase()
                    elif key == 13:
                        self._speak_phrase()

                    loop_end = time.perf_counter()
                    self.loop_times_ms.append((loop_end - loop_start) * 1000.0)

        finally:
            cap.release()
            cv2.destroyAllWindows()
            self.speech_worker.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Realtime phrase translator using low-latency sign classifier."
    )
    parser.add_argument("--checkpoint", default="", help="Path to best_model.pt")
    parser.add_argument("--model-path", default="", help="Path to hand_landmarker.task")
    parser.add_argument("--font-path", default="", help="Path to .ttf font for Ukrainian text")

    parser.add_argument("--camera-index", type=int, default=0)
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

    parser.add_argument("--process-width", type=int, default=448)
    parser.add_argument("--process-height", type=int, default=336)

    parser.add_argument("--display-width", type=int, default=1280)
    parser.add_argument("--display-height", type=int, default=720)
    parser.add_argument("--panel-refresh-ms", type=int, default=120)

    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")

    parser.add_argument("--confidence-threshold", type=float, default=0.65)
    parser.add_argument("--min-detected-ratio", type=float, default=0.60)
    parser.add_argument("--smoothing-alpha", type=float, default=0.25)

    parser.add_argument("--working-sequence-length", type=int, default=16)
    parser.add_argument("--min-frames-before-predict", type=int, default=12)
    parser.add_argument("--inference-stride", type=int, default=1)
    parser.add_argument("--stable-history-size", type=int, default=4)
    parser.add_argument("--stable-min-votes", type=int, default=2)
    parser.add_argument("--no-hand-reset-frames", type=int, default=8)
    parser.add_argument("--add-same-word-cooldown", type=float, default=0.8)

    parser.add_argument("--no-tts", action="store_true", help="Disable voice output")
    parser.add_argument("--tts-cooldown", type=float, default=1.5)
    parser.add_argument("--tts-voice", default="uk-UA-PolinaNeural")
    parser.add_argument("--tts-rate", default="-10%")
    parser.add_argument("--tts-volume", default="+0%")
    parser.add_argument("--tts-pitch", default="+0Hz")

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    checkpoint_path = resolve_checkpoint_path(args.checkpoint)
    model_path = resolve_model_path(args.model_path)
    font_path = resolve_font_path(args.font_path)

    translator = RealtimePhraseTranslator(
        checkpoint_path=checkpoint_path,
        model_path=model_path,
        font_path=font_path,
        camera_index=args.camera_index,
        confidence_threshold=args.confidence_threshold,
        min_detected_ratio=args.min_detected_ratio,
        smoothing_alpha=args.smoothing_alpha,
        camera_width=args.camera_width,
        camera_height=args.camera_height,
        camera_fps=args.camera_fps,
        camera_fourcc=args.camera_fourcc,
        camera_backend=args.camera_backend,
        process_width=args.process_width,
        process_height=args.process_height,
        display_width=args.display_width,
        display_height=args.display_height,
        panel_refresh_ms=args.panel_refresh_ms,
        device=args.device,
        working_sequence_length=args.working_sequence_length,
        min_frames_before_predict=args.min_frames_before_predict,
        inference_stride=args.inference_stride,
        stable_history_size=args.stable_history_size,
        stable_min_votes=args.stable_min_votes,
        no_hand_reset_frames=args.no_hand_reset_frames,
        add_same_word_cooldown=args.add_same_word_cooldown,
        enable_tts=not args.no_tts,
        tts_cooldown_seconds=args.tts_cooldown,
        tts_voice=args.tts_voice,
        tts_rate=args.tts_rate,
        tts_volume=args.tts_volume,
        tts_pitch=args.tts_pitch,
    )
    translator.run()


if __name__ == "__main__":
    main()