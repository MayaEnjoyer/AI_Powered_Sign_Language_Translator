from __future__ import annotations

import argparse
import asyncio
import json
import os
import queue
import sys
import threading
import tkinter as tk
import time
import uuid
import warnings
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from tkinter import font as tkfont
from tkinter import messagebox
from typing import Any

import cv2
import edge_tts
import mediapipe as mp
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont, ImageTk

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
warnings.filterwarnings(
    "ignore",
    message="pkg_resources is deprecated as an API.*",
    category=UserWarning,
)
import pygame


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.labels import display_label
from src.inference.landmarks import (
    HAND_CONNECTIONS,
    build_feature_vector_from_mediapipe_result,
    normalize_frame,
)
from src.inference.stabilizer import (
    StableCommitTracker,
    StableDecisionFilter,
    required_observation_frames,
)
from src.models.landmark_gru import LandmarkGRUClassifier

DEFAULT_MEDIAPIPE_MODEL = PROJECT_ROOT / "models" / "mediapipe" / "hand_landmarker.task"

PROFILE_LABELS = {
    "max_speed": "Rýchlosť",
    "balanced": "Vyvážený",
    "more_stable": "Stabilita",
}
VERBOSITY_LABELS = {
    "minimal": "Minimum",
    "normal": "Štandard",
    "debug": "Rozšírené",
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


@dataclass
class RuntimeProfile:
    name: str
    process_width: int
    process_height: int
    panel_refresh_ms: int
    confidence_threshold: float
    min_detected_ratio: float
    smoothing_alpha: float
    inference_stride: int
    stable_history_size: int
    stable_min_votes: int
    no_hand_reset_frames: int
    same_label_emit_cooldown: float
    min_prediction_buffer_ratio: float
    min_visible_commit_ratio: float
    stable_commit_consecutive: int
    release_commit_frames: int


@dataclass
class RuntimeMode:
    name: str
    title: str
    auto_speak_word: bool
    show_subtitles: bool


class LatestFrameReader:
    def __init__(self, cap: cv2.VideoCapture) -> None:
        self.cap = cap
        self.lock = threading.Lock()
        self.new_frame_event = threading.Event()
        self.stop_event = threading.Event()
        self.frame: np.ndarray | None = None
        self.frame_id = 0
        self.read_failed = False
        self.thread = threading.Thread(target=self._read_loop, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def _read_loop(self) -> None:
        while not self.stop_event.is_set():
            ok, frame = self.cap.read()
            if not ok:
                self.read_failed = True
                time.sleep(0.01)
                continue

            with self.lock:
                self.frame = frame
                self.frame_id += 1
                self.read_failed = False
                self.new_frame_event.set()

    def read_latest(
        self,
        last_seen_frame_id: int,
        timeout_seconds: float = 1.0,
    ) -> tuple[bool, np.ndarray | None, int]:
        deadline = time.monotonic() + timeout_seconds

        while time.monotonic() < deadline and not self.stop_event.is_set():
            with self.lock:
                if self.frame is not None and self.frame_id != last_seen_frame_id:
                    return True, self.frame.copy(), self.frame_id

            remaining = max(0.0, min(0.03, deadline - time.monotonic()))
            if remaining <= 0.0:
                break
            self.new_frame_event.wait(timeout=remaining)
            self.new_frame_event.clear()

        with self.lock:
            if self.frame is not None:
                return True, self.frame.copy(), self.frame_id

        return False, None, last_seen_frame_id

    def close(self) -> None:
        self.stop_event.set()
        self.new_frame_event.set()
        self.thread.join(timeout=1.5)


def resolve_checkpoint_path(user_value: str | None) -> Path:
    if user_value:
        path = Path(user_value)
        if not path.exists():
            raise FileNotFoundError(f"Súbor modelu sa nenašiel: {path}")
        return path

    candidates = sorted(
        (PROJECT_ROOT / "models" / "checkpoints").glob("*/best_model.pt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError("V priečinku models/checkpoints sa nenašiel súbor best_model.pt")
    return candidates[0]


def resolve_model_path(user_value: str | None) -> Path:
    if user_value:
        path = Path(user_value)
        if not path.exists():
            raise FileNotFoundError(f"Model MediaPipe sa nenašiel: {path}")
        return path

    if DEFAULT_MEDIAPIPE_MODEL.exists():
        return DEFAULT_MEDIAPIPE_MODEL

    raise FileNotFoundError(
        "V projekte sa nenašiel súbor hand_landmarker.task.\n"
        f"Očakávaná cesta: {DEFAULT_MEDIAPIPE_MODEL}"
    )


def resolve_font_path(user_value: str | None) -> Path | None:
    if user_value:
        path = Path(user_value)
        if not path.exists():
            raise FileNotFoundError(f"Písmo sa nenašlo: {path}")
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


def draw_rounded_rect_bgr(
    frame: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    radius: int,
    color: tuple[int, int, int],
    alpha: float = 1.0,
) -> None:
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(frame.shape[1] - 1, x2), min(frame.shape[0] - 1, y2)
    if x2 <= x1 or y2 <= y1:
        return

    radius = max(0, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))
    target = frame if alpha >= 1.0 else frame.copy()

    cv2.rectangle(target, (x1 + radius, y1), (x2 - radius, y2), color, -1)
    cv2.rectangle(target, (x1, y1 + radius), (x2, y2 - radius), color, -1)
    if radius > 0:
        cv2.circle(target, (x1 + radius, y1 + radius), radius, color, -1, cv2.LINE_AA)
        cv2.circle(target, (x2 - radius, y1 + radius), radius, color, -1, cv2.LINE_AA)
        cv2.circle(target, (x1 + radius, y2 - radius), radius, color, -1, cv2.LINE_AA)
        cv2.circle(target, (x2 - radius, y2 - radius), radius, color, -1, cv2.LINE_AA)

    if alpha < 1.0:
        cv2.addWeighted(target, alpha, frame, 1.0 - alpha, 0.0, frame)


def draw_progress_bar_bgr(
    frame: np.ndarray,
    x: int,
    y: int,
    width: int,
    height: int,
    value: float,
    fill_color: tuple[int, int, int],
    track_color: tuple[int, int, int] = (49, 55, 62),
) -> None:
    clamped = max(0.0, min(1.0, float(value)))
    draw_rounded_rect_bgr(frame, x, y, x + width, y + height, 6, track_color)
    fill_width = int(width * clamped)
    if fill_width > 0:
        draw_rounded_rect_bgr(
            frame,
            x,
            y,
            x + max(height, fill_width),
            y + height,
            6,
            fill_color,
        )


def draw_hand_landmarks(
    frame: np.ndarray,
    hand_landmarks: Any,
    handedness_label: str,
    handedness_score: float,
    font_path: Path | None = None,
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
    hand_name = {"Left": "Ľavá", "Right": "Pravá"}.get(handedness_label, "Neznáma")
    text = f"{hand_name} ({handedness_score:.2f})"
    font = get_font(font_path or resolve_font_path(None), 20)
    left, top, right, bottom = font.getbbox(text)
    label_w, label_h = right - left + 4, bottom - top + 4
    x = max(0, min(wrist_x, w - label_w))
    y = max(0, min(wrist_y - label_h - 12, h - label_h))
    # Render only the label region so Slovak diacritics do not require a full-frame copy.
    region = frame[y:min(h, y + label_h), x:min(w, x + label_w)]
    if region.size:
        label_image = Image.fromarray(cv2.cvtColor(region, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(label_image)
        draw.text((2 - left, 2 - top), text, font=font, fill=(0, 0, 0))
        draw.text((1 - left, 1 - top), text, font=font, fill=(50, 255, 50))
        region[:] = cv2.cvtColor(np.asarray(label_image), cv2.COLOR_RGB2BGR)


def wrap_text_by_pixel_width(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
) -> list[str]:
    words = text.split()
    if not words:
        return []

    lines: list[str] = []
    current = words[0]

    for word in words[1:]:
        candidate = f"{current} {word}"
        bbox = draw.textbbox((0, 0), candidate, font=font)
        width = bbox[2] - bbox[0]
        if width <= max_width:
            current = candidate
        else:
            lines.append(current)
            current = word

    lines.append(current)
    return lines


def render_youtube_subtitle_bar(
    canvas_bgr: np.ndarray,
    text: str,
    video_x: int,
    video_y: int,
    video_w: int,
    video_h: int,
    font_path: Path | None,
) -> np.ndarray:
    if not text.strip():
        return canvas_bgr

    image = Image.fromarray(cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    font_size = max(26, min(38, video_w // 26))
    font = get_font(font_path, font_size)
    max_text_width = int(video_w * 0.78)
    lines = wrap_text_by_pixel_width(draw, text, font, max_text_width)
    if not lines:
        return canvas_bgr

    line_boxes = [draw.textbbox((0, 0), line, font=font) for line in lines]
    line_widths = [box[2] - box[0] for box in line_boxes]
    line_heights = [box[3] - box[1] for box in line_boxes]

    content_width = max(line_widths)
    content_height = sum(line_heights) + (len(lines) - 1) * 8

    padding_x = 28
    padding_y = 16
    box_w = content_width + padding_x * 2
    box_h = content_height + padding_y * 2

    box_x1 = video_x + (video_w - box_w) // 2
    box_y1 = video_y + video_h - box_h - 34
    box_x2 = box_x1 + box_w
    box_y2 = box_y1 + box_h

    draw.rounded_rectangle(
        (box_x1, box_y1, box_x2, box_y2),
        radius=8,
        fill=(11, 14, 18, 222),
        outline=(68, 220, 185, 210),
        width=1,
    )
    draw.rectangle((box_x1 + 12, box_y1, box_x2 - 12, box_y1 + 3), fill=(68, 220, 185, 230))

    current_y = box_y1 + padding_y
    for line, line_w, line_h in zip(lines, line_widths, line_heights):
        text_x = video_x + (video_w - line_w) // 2
        draw.text((text_x + 1, current_y + 1), line, font=font, fill=(0, 0, 0, 160))
        draw.text((text_x, current_y), line, font=font, fill=(248, 250, 252, 255))
        current_y += line_h + 8

    composed = Image.alpha_composite(image, overlay).convert("RGB")
    return cv2.cvtColor(np.asarray(composed), cv2.COLOR_RGB2BGR)


class SpeechWorker:
    def __init__(
        self,
        enabled: bool = True,
        voice: str = "sk-SK-ViktoriaNeural",
        rate: str = "-10%",
        volume: str = "+0%",
        pitch: str = "+0Hz",
        cooldown_seconds: float = 1.5,
    ) -> None:
        self.enabled = False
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
        if enabled:
            self.set_enabled(True)

    def _start(self) -> None:
        if self.thread is not None and self.thread.is_alive():
            return

        self.stop_event.clear()

        if not self.pygame_ready:
            try:
                pygame.mixer.init()
                self.pygame_ready = True
            except Exception as exc:
                self.pygame_ready = False
                print(f"[UPOZORNENIE] Nepodarilo sa inicializovať zvuk pygame: {exc}")
                return

        self.thread = threading.Thread(target=self._worker_loop, daemon=True)
        self.thread.start()

    def set_enabled(self, enabled: bool) -> None:
        self.enabled = enabled
        if enabled:
            self._start()
            return

        while self.queue.qsize() > 0:
            try:
                self.queue.get_nowait()
            except queue.Empty:
                break

        if self.pygame_ready:
            try:
                pygame.mixer.music.stop()
            except Exception:
                pass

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
                print(f"[UPOZORNENIE] Prehrávanie hlasového výstupu Edge TTS zlyhalo: {exc}")
            finally:
                try:
                    if audio_path.exists():
                        audio_path.unlink()
                except Exception:
                    pass

    def speak(self, text: str) -> None:
        if not self.enabled or not text:
            return

        self._start()
        if not self.pygame_ready:
            return

        now = time.monotonic()
        if text == self.last_text and (now - self.last_time) < self.cooldown_seconds:
            return

        self.last_text = text
        self.last_time = now

        while self.queue.qsize() > 1:
            try:
                self.queue.get_nowait()
            except queue.Empty:
                break

        self.queue.put(text)

    def close(self) -> None:
        self.enabled = False
        self.stop_event.set()
        self.queue.put(None)

        if self.thread is not None:
            self.thread.join(timeout=1.5)

        if self.pygame_ready:
            try:
                pygame.mixer.quit()
            except Exception:
                pass
            self.pygame_ready = False


class PhraseSessionLogger:
    def __init__(
        self,
        enabled: bool,
        checkpoint_path: Path,
        model_path: Path,
        initial_profile: str,
        initial_mode: str,
        device: str,
        working_sequence_length: int,
        min_frames_before_predict: int,
    ) -> None:
        self.enabled = enabled
        self.output_dir = PROJECT_ROOT / "logs" / "phrase_history"
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.output_path = self.output_dir / f"phrase_session_{self.session_id}.json"

        self.payload: dict[str, Any] = {
            "session_id": self.session_id,
            "started_at": self._now(),
            "ended_at": None,
            "current_phrase": "",
            "final_phrase": "",
            "events": [],
            "meta": {
                "checkpoint_path": str(checkpoint_path),
                "mediapipe_model_path": str(model_path),
                "initial_profile": initial_profile,
                "initial_mode": initial_mode,
                "device": device,
                "working_sequence_length": working_sequence_length,
                "min_frames_before_predict": min_frames_before_predict,
            },
        }

        self._save()

    @staticmethod
    def _now() -> str:
        return datetime.now().isoformat(timespec="seconds")

    def _save(self) -> None:
        if not self.enabled:
            return
        self.output_path.write_text(
            json.dumps(self.payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def set_phrase(self, phrase: str) -> None:
        if not self.enabled:
            return
        self.payload["current_phrase"] = phrase
        self._save()

    def add_event(self, event_type: str, **kwargs: Any) -> None:
        if not self.enabled:
            return
        self.payload["events"].append(
            {
                "type": event_type,
                "timestamp": self._now(),
                **kwargs,
            }
        )
        self._save()

    def finalize(self, final_phrase: str) -> None:
        if not self.enabled:
            return
        self.payload["current_phrase"] = final_phrase
        self.payload["final_phrase"] = final_phrase
        self.payload["ended_at"] = self._now()
        self._save()


class UnifiedRealtimeApp:
    def __init__(
        self,
        checkpoint_path: Path,
        model_path: Path,
        font_path: Path | None,
        camera_index: int = 0,
        camera_width: int = 1280,
        camera_height: int = 720,
        camera_fps: float = 30.0,
        camera_fourcc: str = "MJPG",
        camera_backend: str = "auto",
        display_width: int = 1920,
        display_height: int = 1080,
        panel_verbosity: str = "normal",
        profile_name: str = "balanced",
        mode_name: str = "voice_and_subtitles",
        device: str = "auto",
        working_sequence_length: int = 12,
        min_frames_before_predict: int = 8,
        enable_tts: bool = True,
        tts_cooldown_seconds: float = 1.5,
        tts_voice: str = "sk-SK-ViktoriaNeural",
        tts_rate: str = "-10%",
        tts_volume: str = "+0%",
        tts_pitch: str = "+0Hz",
    ) -> None:
        self.checkpoint_path = checkpoint_path
        self.model_path = model_path
        self.font_path = font_path

        self.camera_index = camera_index
        self.camera_width = camera_width
        self.camera_height = camera_height
        self.camera_fps = camera_fps
        self.camera_fourcc = camera_fourcc.strip().upper()
        self.camera_backend = camera_backend.strip().lower()

        self.display_width = max(1280, display_width)
        self.display_height = max(720, display_height)
        self.panel_verbosity = panel_verbosity
        self.initial_panel_verbosity = panel_verbosity

        self.device = self._resolve_device(device)
        if self.device.type == "cpu":
            torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
        self.checkpoint = torch.load(self.checkpoint_path, map_location=self.device)

        self.training_sequence_length = int(self.checkpoint["sequence_length"])
        self.source_sequence_length = int(
            self.checkpoint.get("source_sequence_length", self.training_sequence_length)
        )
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

        self.profiles = self._build_profiles()
        self.profile_order = ["max_speed", "balanced", "more_stable"]
        if profile_name not in self.profiles:
            raise ValueError(f"Neznámy profil: {profile_name}")
        self.profile = self.profiles[profile_name]
        self.initial_profile_name = self.profile.name

        self.modes = self._build_modes()
        self.mode_order = ["voice_only", "voice_and_subtitles", "subtitles_only"]
        if mode_name not in self.modes:
            raise ValueError(f"Neznámy režim: {mode_name}")
        self.mode = self.modes[mode_name]
        self.initial_mode_name = self.mode.name

        self.normalized_feature_buffer: deque[np.ndarray] = deque(
            maxlen=self.working_sequence_length
        )
        self.hands_buffer: deque[int] = deque(maxlen=self.working_sequence_length)
        self.decision_filter = StableDecisionFilter(
            history_size=self.profile.stable_history_size,
            min_votes=self.profile.stable_min_votes,
            confidence_threshold=self.profile.confidence_threshold,
        )
        self.commit_tracker = StableCommitTracker(
            min_consecutive=self.profile.stable_commit_consecutive,
        )

        self.smoothed_probs: np.ndarray | None = None
        self.last_infer_frame_index = -10_000
        self.no_hand_streak = 0
        self.gesture_observed_frames = 0

        self.current_best_label = ""
        self.current_best_conf = 0.0
        self.current_top_predictions: list[tuple[str, float]] = []
        self.last_stable_label = ""
        self.last_stable_conf = 0.0
        self.last_inference_ms = 0.0

        self.last_committed_label = ""
        self.last_committed_time = 0.0
        self.current_gesture_committed = False

        self.loop_times_ms: deque[float] = deque(maxlen=120)

        self.status_message = "Ukážte posunok"
        self.status_until = 0.0

        self.tts_enabled = bool(enable_tts)
        self.initial_tts_enabled = self.tts_enabled

        self.live_subtitle_text = ""
        self.live_subtitle_until = 0.0

        self._ui_hit_zones: list[tuple[str, tuple[int, int, int, int]]] = []

        self.speech_worker = SpeechWorker(
            enabled=self.tts_enabled,
            voice=tts_voice,
            rate=tts_rate,
            volume=tts_volume,
            pitch=tts_pitch,
            cooldown_seconds=tts_cooldown_seconds,
        )

        self.logger = PhraseSessionLogger(
            enabled=False,
            checkpoint_path=self.checkpoint_path,
            model_path=self.model_path,
            initial_profile=self.initial_profile_name,
            initial_mode=self.initial_mode_name,
            device=str(self.device),
            working_sequence_length=self.working_sequence_length,
            min_frames_before_predict=self.min_frames_before_predict,
        )

    def _build_profiles(self) -> dict[str, RuntimeProfile]:
        return {
            "max_speed": RuntimeProfile(
                name="max_speed",
                process_width=320,
                process_height=240,
                panel_refresh_ms=220,
                confidence_threshold=0.60,
                min_detected_ratio=0.50,
                smoothing_alpha=0.20,
                inference_stride=1,
                stable_history_size=3,
                stable_min_votes=2,
                no_hand_reset_frames=5,
                same_label_emit_cooldown=0.70,
                min_prediction_buffer_ratio=0.67,
                min_visible_commit_ratio=0.84,
                stable_commit_consecutive=2,
                release_commit_frames=2,
            ),
            "balanced": RuntimeProfile(
                name="balanced",
                process_width=384,
                process_height=288,
                panel_refresh_ms=180,
                confidence_threshold=0.63,
                min_detected_ratio=0.55,
                smoothing_alpha=0.22,
                inference_stride=1,
                stable_history_size=3,
                stable_min_votes=2,
                no_hand_reset_frames=6,
                same_label_emit_cooldown=0.85,
                min_prediction_buffer_ratio=0.67,
                min_visible_commit_ratio=1.00,
                stable_commit_consecutive=2,
                release_commit_frames=3,
            ),
            "more_stable": RuntimeProfile(
                name="more_stable",
                process_width=448,
                process_height=336,
                panel_refresh_ms=160,
                confidence_threshold=0.70,
                min_detected_ratio=0.62,
                smoothing_alpha=0.28,
                inference_stride=1,
                stable_history_size=5,
                stable_min_votes=3,
                no_hand_reset_frames=8,
                same_label_emit_cooldown=1.00,
                min_prediction_buffer_ratio=0.84,
                min_visible_commit_ratio=1.00,
                stable_commit_consecutive=3,
                release_commit_frames=4,
            ),
        }

    def _build_modes(self) -> dict[str, RuntimeMode]:
        return {
            "voice_only": RuntimeMode(
                name="voice_only",
                title="Hlasový výstup posunkov",
                auto_speak_word=True,
                show_subtitles=False,
            ),
            "voice_and_subtitles": RuntimeMode(
                name="voice_and_subtitles",
                title="Hlas + titulky",
                auto_speak_word=True,
                show_subtitles=True,
            ),
            "subtitles_only": RuntimeMode(
                name="subtitles_only",
                title="Iba titulky",
                auto_speak_word=False,
                show_subtitles=True,
            ),
        }

    @staticmethod
    def _resolve_device(device: str) -> torch.device:
        normalized = device.strip().lower()
        if normalized == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if normalized == "cpu":
            return torch.device("cpu")
        if normalized == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("Požadované zariadenie CUDA nie je dostupné.")
            return torch.device("cuda")
        raise ValueError("Parameter device musí byť: auto, cpu alebo cuda")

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
            raise ValueError("Parameter camera_backend musí byť: auto, any, msmf alebo dshow")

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
        meta = self.label_map.get(label_id, {})
        fallback = str(meta.get("display_name", "")).strip() or None
        return display_label(label_id, fallback, language="sk")

    def _required_prediction_frames(self) -> int:
        return required_observation_frames(
            window_size=self.working_sequence_length,
            min_frames=self.min_frames_before_predict,
            min_ratio=self.profile.min_prediction_buffer_ratio,
        )

    def _required_visible_commit_frames(self) -> int:
        return required_observation_frames(
            window_size=self.working_sequence_length,
            min_frames=self._required_prediction_frames(),
            min_ratio=self.profile.min_visible_commit_ratio,
        )

    def _tts_ready(self) -> bool:
        return self.tts_enabled and self.speech_worker.pygame_ready

    def _clear_runtime_state(self) -> None:
        self.normalized_feature_buffer.clear()
        self.hands_buffer.clear()
        self.decision_filter.clear()
        self.commit_tracker.clear()
        self.smoothed_probs = None
        self.current_best_label = ""
        self.current_best_conf = 0.0
        self.current_top_predictions = []
        self.last_stable_label = ""
        self.last_stable_conf = 0.0
        self.last_committed_label = ""
        self.last_committed_time = 0.0
        self.current_gesture_committed = False
        self.last_infer_frame_index = -10_000
        self.no_hand_streak = 0
        self.gesture_observed_frames = 0
        self.live_subtitle_text = ""
        self.live_subtitle_until = 0.0

    def _set_status(self, message: str, seconds: float = 1.3) -> None:
        self.status_message = message
        self.status_until = time.monotonic() + seconds

    def _snapshot_top_predictions(self) -> list[dict[str, Any]]:
        return [
            {"label": self._pretty_name(label_id), "confidence": float(conf)}
            for label_id, conf in self.current_top_predictions
        ]

    def _log_event(self, event_type: str, **kwargs: Any) -> None:
        self.logger.add_event(
            event_type,
            mode=self.mode.name,
            profile=self.profile.name,
            stable_word=self._pretty_name(self.last_stable_label) if self.last_stable_label else "",
            stable_confidence=float(self.last_stable_conf),
            top_predictions=self._snapshot_top_predictions(),
            **kwargs,
        )

    def _switch_mode(self, mode_name: str) -> None:
        if mode_name not in self.modes:
            raise ValueError(f"Neznámy režim: {mode_name}")
        if mode_name == self.mode.name:
            return
        self.mode = self.modes[mode_name]
        self.live_subtitle_text = ""
        self.live_subtitle_until = 0.0
        self._set_status(f"Režim: {self.mode.title}")
        self._log_event("mode_changed", new_mode=self.mode.name)

    def _set_profile(self, profile_name: str) -> None:
        if profile_name not in self.profiles:
            raise ValueError(f"Neznámy profil: {profile_name}")
        if profile_name == self.profile.name:
            return
        self.profile = self.profiles[profile_name]
        self.decision_filter = StableDecisionFilter(
            history_size=self.profile.stable_history_size,
            min_votes=self.profile.stable_min_votes,
            confidence_threshold=self.profile.confidence_threshold,
        )
        self.commit_tracker = StableCommitTracker(
            min_consecutive=self.profile.stable_commit_consecutive,
        )
        self._set_status(f"Profil: {PROFILE_LABELS[self.profile.name]}")
        self._log_event("profile_changed")

    def _cycle_profile(self) -> None:
        current_index = self.profile_order.index(self.profile.name)
        next_index = (current_index + 1) % len(self.profile_order)
        self._set_profile(self.profile_order[next_index])

    def _set_panel_verbosity(self, verbosity: str) -> None:
        allowed = {"minimal", "normal", "debug"}
        if verbosity not in allowed:
            raise ValueError(f"Nepodporovaná úroveň podrobností: {verbosity}")
        if verbosity == self.panel_verbosity:
            return
        self.panel_verbosity = verbosity
        self._set_status(f"Podrobnosti: {VERBOSITY_LABELS[self.panel_verbosity]}")

    def _cycle_panel_verbosity(self) -> None:
        order = ["minimal", "normal", "debug"]
        idx = order.index(self.panel_verbosity)
        self._set_panel_verbosity(order[(idx + 1) % len(order)])

    def _set_tts_enabled(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if enabled == self.tts_enabled:
            return
        self.tts_enabled = enabled
        self.speech_worker.set_enabled(self.tts_enabled)
        self._set_status(f"Hlasový výstup: {'zapnutý' if self.tts_enabled else 'vypnutý'}")
        self._log_event("tts_toggled", enabled=self.tts_enabled)

    def _toggle_tts(self) -> None:
        self._set_tts_enabled(not self.tts_enabled)

    def _reset_session(self) -> None:
        self._set_profile(self.initial_profile_name)
        self._switch_mode(self.initial_mode_name)
        self._set_panel_verbosity(self.initial_panel_verbosity)
        self._set_tts_enabled(self.initial_tts_enabled)
        self._clear_runtime_state()

    def _build_feature_vector(self, result: Any) -> tuple[np.ndarray, int]:
        return build_feature_vector_from_mediapipe_result(result)

    @torch.inference_mode()
    def _predict(self, sequence: np.ndarray) -> tuple[str, float, list[tuple[str, float]], float]:
        start = time.perf_counter()

        x = torch.from_numpy(sequence[None, ...]).to(self.device, dtype=torch.float32)
        logits = self.model(x)
        probs = torch.softmax(logits, dim=1).squeeze(0).detach().cpu().numpy()

        if self.smoothed_probs is None:
            self.smoothed_probs = probs
        else:
            self.smoothed_probs = (
                self.profile.smoothing_alpha * probs
                + (1.0 - self.profile.smoothing_alpha) * self.smoothed_probs
            )

        top_indices = np.argsort(self.smoothed_probs)[::-1][:3]
        top_predictions: list[tuple[str, float]] = []

        for idx in top_indices:
            label_id = self.inverse_label_map[int(idx)]["label_id"]
            top_predictions.append((label_id, float(self.smoothed_probs[idx])))

        best_idx = int(top_indices[0])
        best_label_id = self.inverse_label_map[best_idx]["label_id"]
        best_conf = float(self.smoothed_probs[best_idx])

        infer_ms = (time.perf_counter() - start) * 1000.0
        return best_label_id, best_conf, top_predictions, infer_ms

    def _update_stable_decision(self, label_id: str, confidence: float) -> bool:
        decision = self.decision_filter.update(label_id, confidence)
        if decision is None:
            return False

        self.last_stable_label = decision.label_id
        self.last_stable_conf = decision.confidence
        commit_decision = self.commit_tracker.update(decision.label_id)
        return bool(
            not self.current_gesture_committed
            and commit_decision
            and commit_decision.ready
            and self.gesture_observed_frames >= self._required_visible_commit_frames()
        )

    def _maybe_commit_on_release(self) -> bool:
        if self.current_gesture_committed or not self.last_stable_label:
            return False
        if self.no_hand_streak < self.profile.release_commit_frames:
            return False
        if self.gesture_observed_frames < self._required_prediction_frames():
            return False

        self._commit_stable_label()
        self._clear_runtime_state()
        return True

    def _handle_no_hand_frame(self) -> bool:
        self.no_hand_streak += 1

        if self.current_gesture_committed and self.no_hand_streak >= self.profile.release_commit_frames:
            self._clear_runtime_state()
            return True

        if self._maybe_commit_on_release():
            return True

        if self.no_hand_streak >= self.profile.no_hand_reset_frames:
            self._clear_runtime_state()
            return True

        return False

    def _should_commit_label(self, label_id: str) -> bool:
        now = time.monotonic()
        if label_id != self.last_committed_label:
            return True
        return (now - self.last_committed_time) >= self.profile.same_label_emit_cooldown

    def _commit_stable_label(self) -> bool:
        if not self.last_stable_label or self.current_gesture_committed:
            return False

        if not self._should_commit_label(self.last_stable_label):
            return False

        word = self._pretty_name(self.last_stable_label)
        self.last_committed_label = self.last_stable_label
        self.last_committed_time = time.monotonic()
        self.current_gesture_committed = True

        if self.mode.auto_speak_word and self._tts_ready():
            self.speech_worker.speak(word)

        if self.mode.show_subtitles:
            self.live_subtitle_text = word
            self.live_subtitle_until = time.monotonic() + 2.4

        self._log_event(
            "stable_word_committed",
            committed_word=word,
            auto_spoken=bool(self.mode.auto_speak_word and self._tts_ready()),
            subtitle_shown=bool(self.mode.show_subtitles),
        )
        return True

    def _current_subtitle_text(self) -> str:
        if not self.mode.show_subtitles:
            return ""

        if time.monotonic() <= self.live_subtitle_until:
            return self.live_subtitle_text

        return ""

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
        canvas[:, :] = (10, 12, 14)

        avg_loop_ms = float(sum(self.loop_times_ms) / len(self.loop_times_ms)) if self.loop_times_ms else 0.0
        proc_fps_avg = 1000.0 / avg_loop_ms if avg_loop_ms > 1e-6 else 0.0
        first_predict_latency_sec = (
            self._required_prediction_frames() / proc_fps_avg if proc_fps_avg > 1e-6 else 0.0
        )

        margin = 24
        header_h = 68
        footer_h = 92
        video_box_y = header_h + 12
        video_box_h = self.display_height - header_h - footer_h - 28
        video_box_w = min(self.display_width - margin * 2, int(video_box_h * 16 / 9))
        video_box_x = (self.display_width - video_box_w) // 2

        src_h, src_w = frame.shape[:2]
        scale = min(video_box_w / src_w, video_box_h / src_h)
        resized_w = max(1, int(src_w * scale))
        resized_h = max(1, int(src_h * scale))

        interpolation = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
        resized = cv2.resize(frame, (resized_w, resized_h), interpolation=interpolation)

        paste_x = video_box_x + (video_box_w - resized_w) // 2
        paste_y = video_box_y + (video_box_h - resized_h) // 2

        draw_rounded_rect_bgr(
            canvas,
            0,
            0,
            self.display_width,
            header_h,
            0,
            (16, 19, 23),
        )
        draw_rounded_rect_bgr(
            canvas,
            video_box_x - 2,
            video_box_y - 2,
            video_box_x + video_box_w + 2,
            video_box_y + video_box_h + 2,
            8,
            (37, 44, 53),
        )
        cv2.rectangle(
            canvas,
            (video_box_x, video_box_y),
            (video_box_x + video_box_w, video_box_y + video_box_h),
            (4, 5, 7),
            -1,
        )
        canvas[paste_y:paste_y + resized_h, paste_x:paste_x + resized_w] = resized
        cv2.rectangle(
            canvas,
            (paste_x, paste_y),
            (paste_x + resized_w, paste_y + resized_h),
            (50, 58, 68),
            1,
            cv2.LINE_AA,
        )

        text_items: list[dict[str, Any]] = []
        hit_zones: list[tuple[str, tuple[int, int, int, int]]] = []

        def add_text(
            text: str,
            x: int,
            y: int,
            size: int,
            fill: tuple[int, int, int] = (245, 247, 250),
            shadow: bool = False,
        ) -> None:
            text_items.append(
                {
                    "text": text,
                    "xy": (x, y),
                    "font_size": size,
                    "fill": fill,
                    "shadow": shadow,
                }
            )

        def short_text(text: str, max_chars: int) -> str:
            return text if len(text) <= max_chars else f"{text[:max_chars - 3]}..."

        def add_hit_zone(action: str, x1: int, y1: int, x2: int, y2: int) -> None:
            hit_zones.append((action, (x1, y1, x2, y2)))

        mode_labels = {
            "voice_only": "Hlas",
            "voice_and_subtitles": "Hlas + titulky",
            "subtitles_only": "Titulky",
        }
        current_label = self._pretty_name(self.current_best_label) if self.current_best_label else ""
        if not current_label:
            required_frames = self._required_prediction_frames()
            if len(self.normalized_feature_buffer) < required_frames:
                current_label = f"Snímky {len(self.normalized_feature_buffer)}/{required_frames}"
            elif self.gesture_observed_frames < self._required_visible_commit_frames():
                current_label = "Dokončite posunok"
            else:
                current_label = "Čakám na posunok"

        stable_label = self._pretty_name(self.last_stable_label) if self.last_stable_label else "—"
        confidence_good = self.current_best_conf >= self.profile.confidence_threshold
        accent_bgr = (191, 212, 45) if confidence_good else (42, 172, 245)
        accent_rgb = (45, 212, 191) if confidence_good else (245, 172, 42)
        muted = (156, 166, 178)
        soft = (213, 219, 228)
        white = (246, 248, 251)

        cv2.circle(canvas, (margin + 18, 34), 7, (191, 212, 45), -1, cv2.LINE_AA)
        add_text("Prekladač posunkov", margin + 36, 18, 22, white)
        add_text("AI v reálnom čase", margin + 36, 43, 13, muted)

        chip_y = 18
        chip_x = margin + 330
        for mode_name in self.mode_order:
            label = mode_labels[mode_name]
            chip_w = 108 if mode_name != "voice_and_subtitles" else 178
            active = self.mode.name == mode_name
            draw_rounded_rect_bgr(
                canvas,
                chip_x,
                chip_y,
                chip_x + chip_w,
                chip_y + 34,
                8,
                (53, 60, 70) if not active else (35, 84, 77),
                1.0,
            )
            add_hit_zone(f"mode:{mode_name}", chip_x, chip_y, chip_x + chip_w, chip_y + 34)
            if active:
                cv2.rectangle(canvas, (chip_x, chip_y + 8), (chip_x + 3, chip_y + 26), accent_bgr, -1)
            add_text(label, chip_x + 14, chip_y + 8, 14, white if active else soft)
            chip_x += chip_w + 10

        status_x = self.display_width - 330
        draw_rounded_rect_bgr(
            canvas,
            status_x,
            16,
            self.display_width - margin,
            54,
            8,
            (24, 29, 35),
            1.0,
        )
        cv2.circle(
            canvas,
            (status_x + 20, 35),
            5,
            (68, 220, 120) if num_detected_hands else (42, 172, 245),
            -1,
            cv2.LINE_AA,
        )
        add_text("NAŽIVO", status_x + 34, 24, 14, white)
        add_text(f"{proc_fps_avg:.1f} FPS", status_x + 98, 24, 14, soft)
        add_text(f"{self.last_inference_ms:.1f} ms", status_x + 182, 24, 14, soft)

        if self.panel_verbosity != "minimal":
            hud_w = 366
            hud_h = 206 if self.panel_verbosity != "debug" else 286
            hud_x = video_box_x + video_box_w - hud_w - 18
            hud_y = video_box_y + 18
            draw_rounded_rect_bgr(
                canvas,
                hud_x,
                hud_y,
                hud_x + hud_w,
                hud_y + hud_h,
                8,
                (12, 16, 21),
                0.86,
            )
            cv2.rectangle(canvas, (hud_x, hud_y), (hud_x + hud_w, hud_y + 3), accent_bgr, -1)
            add_text("Aktuálny posunok", hud_x + 18, hud_y + 20, 14, muted)
            add_text(short_text(current_label, 20), hud_x + 18, hud_y + 48, 30, accent_rgb)
            add_text(f"Istota {self.current_best_conf:.0%}", hud_x + 18, hud_y + 88, 14, soft)
            draw_progress_bar_bgr(
                canvas,
                hud_x + 18,
                hud_y + 112,
                hud_w - 36,
                8,
                self.current_best_conf,
                accent_bgr,
            )
            add_text("Stabilne", hud_x + 18, hud_y + 138, 14, muted)
            add_text(short_text(stable_label, 22), hud_x + 105, hud_y + 138, 16, (125, 211, 252))
            hand_status = "ruky v zábere" if num_detected_hands else "ruky sa nenašli"
            add_text(f"{hand_status} · {last_detected_ratio:.0%}", hud_x + 18, hud_y + 166, 14, soft)
            if self.panel_verbosity == "debug":
                add_text(
                    f"okno {len(self.normalized_feature_buffer)}/{self.working_sequence_length} · prvý odhad ~{first_predict_latency_sec:.2f} s",
                    hud_x + 18,
                    hud_y + 202,
                    12,
                    muted,
                )
                y = hud_y + 226
                for rank, (label_id, conf) in enumerate(self.current_top_predictions[:3], start=1):
                    add_text(f"{rank}. {self._pretty_name(label_id)} {conf:.0%}", hud_x + 18, y, 12, muted)
                    y += 18

        footer_y = self.display_height - footer_h + 14
        draw_rounded_rect_bgr(
            canvas,
            margin,
            footer_y,
            self.display_width - margin,
            footer_y + 54,
            8,
            (16, 19, 23),
            0.96,
        )
        add_text("Stav", margin + 18, footer_y + 10, 13, muted)
        add_text(short_text(self.status_message, 34), margin + 70, footer_y + 10, 15, (253, 224, 71))
        tts_label = "Hlas zapnutý" if self.tts_enabled else "Hlas vypnutý"
        add_text(f"Profil: {PROFILE_LABELS[self.profile.name]}", margin + 18, footer_y + 30, 12, muted)
        add_text(f"{tts_label}", margin + 210, footer_y + 30, 12, muted)

        controls = [
            ("toggle_tts", "Zvuk", 76),
            ("cycle_profile", "Profil", 104),
            ("cycle_details", "Podrobnosti", 112),
            ("reset_runtime", "Obnoviť", 96),
        ]
        control_gap = 10
        controls_w = sum(item[2] for item in controls) + control_gap * (len(controls) - 1)
        control_x = self.display_width - margin - controls_w - 12
        control_y = footer_y + 11
        for action, label, width in controls:
            is_active_control = (
                action == "toggle_tts"
                and self.tts_enabled
            ) or (
                action == "cycle_details"
                and self.panel_verbosity != "minimal"
            )
            draw_rounded_rect_bgr(
                canvas,
                control_x,
                control_y,
                control_x + width,
                control_y + 32,
                8,
                (35, 84, 77) if is_active_control else (35, 40, 47),
                1.0,
            )
            add_hit_zone(action, control_x, control_y, control_x + width, control_y + 32)
            add_text(label, control_x + 14, control_y + 8, 13, white if is_active_control else soft)
            control_x += width + control_gap

        subtitle_text = self._current_subtitle_text()
        if subtitle_text:
            canvas = render_youtube_subtitle_bar(
                canvas_bgr=canvas,
                text=subtitle_text,
                video_x=video_box_x,
                video_y=video_box_y,
                video_w=video_box_w,
                video_h=video_box_h,
                font_path=self.font_path,
            )

        self._ui_hit_zones = hit_zones
        canvas = render_unicode_texts(canvas, text_items, self.font_path)
        return canvas

    def _handle_ui_action(self, action: str) -> bool:
        if action.startswith("mode:"):
            self._switch_mode(action.split(":", 1)[1])
            return True

        if action == "toggle_tts":
            self._toggle_tts()
            return True

        if action == "cycle_profile":
            self._cycle_profile()
            return True

        if action == "cycle_details":
            self._cycle_panel_verbosity()
            return True

        if action == "reset_runtime":
            self._reset_session()
            self._set_status("Relácia bola vymazaná a pôvodné nastavenia obnovené")
            self._log_event("runtime_state_reset")
            return True

        return False

    def _handle_mouse_event(self, event: int, x: int, y: int, flags: int, param: Any) -> None:
        del flags, param
        if event != cv2.EVENT_LBUTTONUP:
            return

        for action, (x1, y1, x2, y2) in reversed(self._ui_hit_zones):
            if x1 <= x <= x2 and y1 <= y <= y2:
                self._handle_ui_action(action)
                return

    def _handle_key(self, key: int) -> bool:
        if key in (27, ord("q"), ord("Q")):
            return False

        if key == ord("1"):
            self._handle_ui_action("mode:voice_only")
        elif key == ord("2"):
            self._handle_ui_action("mode:voice_and_subtitles")
        elif key == ord("3"):
            self._handle_ui_action("mode:subtitles_only")

        elif key in (ord("t"), ord("T")):
            self._handle_ui_action("toggle_tts")

        elif key in (ord("p"), ord("P")):
            self._handle_ui_action("cycle_profile")

        elif key in (ord("o"), ord("O")):
            self._handle_ui_action("cycle_details")

        elif key in (ord("r"), ord("R")):
            self._handle_ui_action("reset_runtime")

        return True

    def run(self) -> None:
        TkRuntimeShell(self).run()
        return

        cap, backend_name = self._open_camera_with_fallback()
        if not cap.isOpened():
            raise RuntimeError(f"Nepodarilo sa otvoriť kameru s indexom {self.camera_index}")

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

        window_name = "Prekladač posunkov"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, self.display_width, self.display_height)
        cv2.setMouseCallback(window_name, self._handle_mouse_event)

        app_start = time.perf_counter()
        frame_index = 0
        last_detected_ratio = 0.0

        print("=" * 100)
        print("Prekladač posunkov v reálnom čase")
        print("=" * 100)
        print(f"Súbor modelu            : {self.checkpoint_path}")
        print(f"Model MediaPipe         : {self.model_path}")
        print(f"Cesta k písmu           : {self.font_path}")
        print(f"Zariadenie              : {self.device}")
        print(f"Rozhranie kamery        : {backend_name}")
        print(f"Dĺžka tréningovej sekv.  : {self.training_sequence_length}")
        print(f"Dĺžka zdrojovej sekv.    : {self.source_sequence_length}")
        print(f"Dĺžka pracovnej sekv.    : {self.working_sequence_length}")
        print(f"Min. snímok na odhad    : {self._required_prediction_frames()}")
        print(f"Min. snímok na potvrdenie: {self._required_visible_commit_frames()}")
        print(f"Snímky na uvoľnenie     : {self.profile.release_commit_frames}")
        print(f"Profil                  : {PROFILE_LABELS[self.profile.name]}")
        print(f"Režim                   : {self.mode.title}")
        print(f"Rozlíšenie spracovania   : {self.profile.process_width}x{self.profile.process_height}")
        print(f"Rozlíšenie zobrazenia    : {self.display_width}x{self.display_height}")
        print(f"Hlasový výstup           : {'zapnutý' if self.tts_enabled else 'vypnutý'}")
        print("=" * 100)
        print("Ovládanie:")
        print("  1 -> iba hlasový výstup")
        print("  2 -> hlas + titulky")
        print("  3 -> iba titulky")
        print("  T -> zapnúť/vypnúť hlasový výstup")
        print("  P -> zmeniť profil spracovania")
        print("  O -> zmeniť úroveň podrobností")
        print("  R -> obnoviť reláciu")
        print("  Q / ESC -> ukončiť")
        print("=" * 100)

        frame_reader = LatestFrameReader(cap)
        frame_reader.start()
        last_camera_frame_id = 0

        try:
            with mp.tasks.vision.HandLandmarker.create_from_options(self.options) as landmarker:
                while True:
                    loop_start = time.perf_counter()

                    ok, frame, last_camera_frame_id = frame_reader.read_latest(
                        last_seen_frame_id=last_camera_frame_id,
                        timeout_seconds=1.0,
                    )
                    if not ok or frame is None:
                        print("[UPOZORNENIE] Nepodarilo sa načítať novú snímku z kamery.")
                        break

                    frame_index += 1
                    frame = cv2.flip(frame, 1)

                    process_frame = frame
                    if (
                        self.profile.process_width > 0
                        and self.profile.process_height > 0
                        and (
                            frame.shape[1] != self.profile.process_width
                            or frame.shape[0] != self.profile.process_height
                        )
                    ):
                        process_frame = cv2.resize(
                            frame,
                            (self.profile.process_width, self.profile.process_height),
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
                            font_path=self.font_path,
                        )

                    normalized_frame = normalize_frame(feature_vector)

                    self.normalized_feature_buffer.append(normalized_frame)
                    self.hands_buffer.append(num_detected_hands)

                    if num_detected_hands > 0:
                        self.no_hand_streak = 0
                        self.gesture_observed_frames += 1
                    else:
                        if self._handle_no_hand_frame():
                            last_detected_ratio = 0.0

                    can_predict = len(self.normalized_feature_buffer) >= self._required_prediction_frames()
                    if can_predict:
                        detected_ratio = float(np.mean(np.asarray(self.hands_buffer) > 0))
                        last_detected_ratio = detected_ratio

                        if detected_ratio >= self.profile.min_detected_ratio:
                            if (frame_index - self.last_infer_frame_index) >= self.profile.inference_stride:
                                sequence = np.asarray(self.normalized_feature_buffer, dtype=np.float32)
                                best_label_id, best_conf, top_predictions, infer_ms = self._predict(sequence)

                                self.last_inference_ms = infer_ms
                                self.last_infer_frame_index = frame_index
                                self.current_best_label = best_label_id
                                self.current_best_conf = best_conf
                                self.current_top_predictions = top_predictions

                                commit_ready = self._update_stable_decision(best_label_id, best_conf)
                                if commit_ready:
                                    self._commit_stable_label()

                    if time.monotonic() > self.status_until:
                        self.status_message = "Pripravené"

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
                    if not self._handle_key(key):
                        break

                    loop_end = time.perf_counter()
                    self.loop_times_ms.append((loop_end - loop_start) * 1000.0)

        finally:
            self.logger.finalize("")
            frame_reader.close()
            cap.release()
            cv2.destroyAllWindows()
            self.speech_worker.close()


class TkRuntimeShell:
    MODE_LABELS = {
        "voice_only": "Hlasový výstup",
        "voice_and_subtitles": "Hlas + titulky",
        "subtitles_only": "Titulky",
    }

    PROFILE_LABELS = PROFILE_LABELS
    DETAIL_LABELS = VERBOSITY_LABELS

    THEME_LABELS = {
        "light": "Svetlá",
        "dark": "Tmavá",
    }

    def __init__(self, runtime: UnifiedRealtimeApp) -> None:
        self.runtime = runtime
        self.theme_palettes = self._build_theme_palettes()
        self.theme_name = "light"
        self._initial_theme_name = self.theme_name
        self.colors = self.theme_palettes[self.theme_name].copy()

        self.root = tk.Tk()
        self.root.title("Prekladač posunkov s umelou inteligenciou")
        initial_width = min(max(self.runtime.display_width, 1440), 1720)
        initial_height = min(max(self.runtime.display_height, 900), 980)
        self.root.geometry(f"{initial_width}x{initial_height}")
        self.root.minsize(1360, 860)
        self.root.configure(bg=self.colors["app_bg"])
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._closed = False
        self._loop_after_id: str | None = None
        self._video_photo: ImageTk.PhotoImage | None = None
        self._video_image_id: int | None = None
        self._frame_reader: LatestFrameReader | None = None
        self._cap: cv2.VideoCapture | None = None
        self._landmarker: Any | None = None
        self._last_video_frame: np.ndarray | None = None

        self._app_start = time.perf_counter()
        self._frame_index = 0
        self._last_camera_frame_id = 0
        self._last_detected_ratio = 0.0
        self._last_num_detected_hands = 0
        self._actual_width = 0
        self._actual_height = 0
        self._actual_fps_reported = 0.0
        self._camera_backend_name = ""
        self._last_dashboard_refresh_at = 0.0
        self._last_video_render_at = 0.0
        self._sidebar_scroll_active_until = 0.0
        self._control_interaction_until = 0.0

        self._mode_buttons: dict[str, tk.Button] = {}
        self._profile_buttons: dict[str, tk.Button] = {}
        self._detail_buttons: dict[str, tk.Button] = {}
        self._prediction_rows: list[dict[str, Any]] = []
        self.theme_value_var = tk.StringVar(value=self.THEME_LABELS[self.theme_name])
        self.theme_switch_canvas: tk.Canvas | None = None
        self.theme_light_label: tk.Label | None = None
        self.theme_dark_label: tk.Label | None = None
        self.sidebar_canvas: tk.Canvas | None = None
        self.sidebar_scrollbar: tk.Scrollbar | None = None
        self.sidebar_inner: tk.Frame | None = None
        self._sidebar_window_id: int | None = None
        self._sidebar_sync_after_id: str | None = None
        self._control_refresh_after_id: str | None = None
        self._control_refresh_tail_after_id: str | None = None

        self.status_var = tk.StringVar(value="Príprava pracovného prostredia")
        self.header_meta_var = tk.StringVar(value="PyTorch + MediaPipe · príprava")
        self.current_word_var = tk.StringVar(value="Čakanie na posunok")
        self.current_conf_var = tk.StringVar(value="Istota 0%")
        self.stable_word_var = tk.StringVar(value="Stabilný výsledok zatiaľ nie je k dispozícii")
        self.subtitle_var = tk.StringVar(value="Titulky sa zobrazia po stabilnom rozpoznaní")
        self.subtitle_meta_var = tk.StringVar(value="Titulky sú zapnuté")
        self.video_meta_var = tk.StringVar(value="Príprava kamery")
        self.session_state_var = tk.StringVar(value="Spustenie")
        self.metric_vars = {
            "hands": tk.StringVar(value="0 z 2"),
            "processing": tk.StringVar(value="0.0 FPS"),
            "latency": tk.StringVar(value="0.0 ms"),
            "profile": tk.StringVar(value=self.PROFILE_LABELS[self.runtime.profile.name]),
            "voice": tk.StringVar(value="Zapnuté" if self.runtime.tts_enabled else "Vypnuté"),
            "camera": tk.StringVar(value="čakanie"),
            "device": tk.StringVar(value=str(self.runtime.device).upper()),
        }
        self.debug_var = tk.StringVar(value="")

        self._build_fonts()
        self._build_layout()
        self._bind_shortcuts()
        self._refresh_control_state()
        self._refresh_dashboard()
        self._fit_window_to_content()
        self._render_placeholder("Príprava kamery")

    def _build_fonts(self) -> None:
        family = "Segoe UI"
        self.fonts = {
            "title": tkfont.Font(family=family, size=20, weight="bold"),
            "subtitle": tkfont.Font(family=family, size=10),
            "section": tkfont.Font(family=family, size=10, weight="bold"),
            "body": tkfont.Font(family=family, size=11),
            "body_bold": tkfont.Font(family=family, size=11, weight="bold"),
            "chip": tkfont.Font(family=family, size=10, weight="bold"),
            "mode": tkfont.Font(family=family, size=10, weight="bold"),
            "metric_value": tkfont.Font(family=family, size=11, weight="bold"),
            "gesture": tkfont.Font(family=family, size=28, weight="bold"),
            "subtitle_value": tkfont.Font(family=family, size=17, weight="bold"),
            "footer": tkfont.Font(family=family, size=10),
        }

    @staticmethod
    def _hex_to_rgb(color: str) -> tuple[int, int, int]:
        value = color.lstrip("#")
        if len(value) != 6:
            raise ValueError(f"Nepodporovaná hodnota farby: {color}")
        return tuple(int(value[i:i + 2], 16) for i in (0, 2, 4))

    def _rgb(self, key: str) -> tuple[int, int, int]:
        return self._hex_to_rgb(self.colors[key])

    def _bgr(self, key: str) -> tuple[int, int, int]:
        red, green, blue = self._rgb(key)
        return blue, green, red

    def _build_theme_palettes(self) -> dict[str, dict[str, str]]:
        return {
            "light": {
                "app_bg": "#EEF2F6",
                "surface": "#F8FAFC",
                "card": "#FFFFFF",
                "border": "#D7DEE8",
                "text": "#16202B",
                "muted": "#5B6B7D",
                "muted_light": "#94A3B8",
                "accent": "#A31F34",
                "accent_dark": "#7F1724",
                "accent_soft": "#FCECEE",
                "success": "#1E7A4D",
                "success_soft": "#EAF5EE",
                "warning": "#B45309",
                "warning_soft": "#FFF3E8",
                "video_bg": "#0B1220",
                "video_shell": "#111827",
                "video_border": "#243244",
                "white": "#F8FAFC",
                "track": "#E2E8F0",
                "switch_track": "#CBD5E1",
                "switch_track_active": "#A31F34",
                "switch_knob": "#FFFFFF",
                "switch_label": "#475569",
                "switch_label_active": "#A31F34",
                "subtitle_disabled": "#D6DEE9",
            },
            "dark": {
                "app_bg": "#09111F",
                "surface": "#0F172A",
                "card": "#111C2E",
                "border": "#243244",
                "text": "#E5EDF5",
                "muted": "#9AACBF",
                "muted_light": "#7C8CA3",
                "accent": "#D14B61",
                "accent_dark": "#A72E46",
                "accent_soft": "#2A1520",
                "success": "#48B784",
                "success_soft": "#112A20",
                "warning": "#F59E0B",
                "warning_soft": "#2A1F0E",
                "video_bg": "#050B15",
                "video_shell": "#0A1220",
                "video_border": "#203047",
                "white": "#F8FAFC",
                "track": "#253247",
                "switch_track": "#253247",
                "switch_track_active": "#D14B61",
                "switch_knob": "#F8FAFC",
                "switch_label": "#C7D2E0",
                "switch_label_active": "#F2B6C1",
                "subtitle_disabled": "#9FB0C7",
            },
        }

    def _set_theme(self, theme_name: str) -> None:
        if theme_name not in self.theme_palettes:
            raise ValueError(f"Neznáma téma: {theme_name}")
        if theme_name == self.theme_name:
            return
        self.theme_name = theme_name
        self.colors = self.theme_palettes[theme_name].copy()
        self.theme_value_var.set(self.THEME_LABELS[theme_name])
        self.runtime._set_status(f"Téma: {self.THEME_LABELS[theme_name]}")
        self._rebuild_layout()

    def _toggle_theme(self) -> None:
        self._set_theme("dark" if self.theme_name == "light" else "light")

    def _rebuild_layout(self) -> None:
        for child in self.root.winfo_children():
            child.destroy()
        self.root.configure(bg=self.colors["app_bg"])
        self._build_layout()
        self.root.update_idletasks()
        self._fit_window_to_content()
        self._refresh_control_state()
        self._refresh_dashboard()
        self._fit_window_to_content()
        if self._last_video_frame is not None:
            self._render_video_frame(self._last_video_frame)
        else:
            self._render_placeholder("Príprava kamery")

    def _fit_window_to_content(self) -> None:
        self.root.update_idletasks()
        current_width = max(1, self.root.winfo_width())
        current_height = max(1, self.root.winfo_height())
        requested_width = max(current_width, self.root.winfo_reqwidth())
        requested_height = max(current_height, self.root.winfo_reqheight())

        screen_width = self.root.winfo_screenwidth()
        screen_height = self.root.winfo_screenheight()
        max_width = max(1360, screen_width - 80)
        max_height = max(860, screen_height - 72)

        target_width = min(requested_width, max_width)
        target_height = min(requested_height, max_height)
        if target_width > current_width or target_height > current_height:
            self.root.geometry(f"{target_width}x{target_height}")

    def _on_sidebar_canvas_configure(self, event: tk.Event) -> None:
        if self.sidebar_canvas is None or self._sidebar_window_id is None:
            return
        self.sidebar_canvas.itemconfigure(self._sidebar_window_id, width=max(1, event.width))
        self._schedule_sidebar_sync()

    def _on_sidebar_inner_configure(self, _event: tk.Event | None = None) -> None:
        self._schedule_sidebar_sync()

    def _schedule_sidebar_sync(self) -> None:
        if self._sidebar_sync_after_id is not None:
            return
        self._sidebar_sync_after_id = self.root.after_idle(self._flush_sidebar_sync)

    def _flush_sidebar_sync(self) -> None:
        self._sidebar_sync_after_id = None
        self._sync_sidebar_scrollregion()

    def _sync_sidebar_scrollregion(self) -> None:
        if self.sidebar_canvas is None or self.sidebar_inner is None:
            return

        scroll_bbox = self.sidebar_canvas.bbox("all")
        if scroll_bbox is None:
            return
        self.sidebar_canvas.configure(scrollregion=scroll_bbox)

        if self.sidebar_scrollbar is None:
            return

        content_height = self.sidebar_inner.winfo_reqheight()
        canvas_height = max(1, self.sidebar_canvas.winfo_height())
        if content_height > canvas_height + 2:
            self.sidebar_scrollbar.grid()
        else:
            self.sidebar_canvas.yview_moveto(0.0)
            self.sidebar_scrollbar.grid_remove()

    def _is_pointer_over_sidebar(self) -> bool:
        if self.sidebar_canvas is None:
            return False

        pointer_x = self.root.winfo_pointerx()
        pointer_y = self.root.winfo_pointery()
        left = self.sidebar_canvas.winfo_rootx()
        top = self.sidebar_canvas.winfo_rooty()
        right = left + self.sidebar_canvas.winfo_width()
        bottom = top + self.sidebar_canvas.winfo_height()
        return left <= pointer_x < right and top <= pointer_y < bottom

    def _on_global_mousewheel(self, event: tk.Event) -> str | None:
        if self.sidebar_canvas is None or self.sidebar_inner is None:
            return None
        if not self._is_pointer_over_sidebar():
            return None

        content_height = self.sidebar_inner.winfo_reqheight()
        canvas_height = max(1, self.sidebar_canvas.winfo_height())
        if content_height <= canvas_height + 2:
            return "break"

        if getattr(event, "num", None) == 4:
            steps = -1
        elif getattr(event, "num", None) == 5:
            steps = 1
        else:
            delta = int(getattr(event, "delta", 0))
            if delta == 0:
                return "break"
            steps = -int(delta / 120)
            if steps == 0:
                steps = -1 if delta > 0 else 1

        self._sidebar_scroll_active_until = time.monotonic() + 0.35
        self.sidebar_canvas.yview_scroll(steps, "units")
        return "break"

    def _draw_theme_switch(self) -> None:
        if self.theme_switch_canvas is None:
            return

        canvas = self.theme_switch_canvas
        canvas.configure(bg=self.colors["surface"])
        canvas.delete("all")
        width = int(canvas.cget("width"))
        height = int(canvas.cget("height"))
        active = self.theme_name == "dark"
        track_color = self.colors["switch_track_active"] if active else self.colors["switch_track"]
        knob_color = self.colors["switch_knob"]
        center_y = height // 2
        left_x = 14
        right_x = width - 14
        canvas.create_line(left_x, center_y, right_x, center_y, width=18, capstyle=tk.ROUND, fill=track_color)

        knob_radius = 10
        knob_center_x = right_x if active else left_x
        canvas.create_oval(
            knob_center_x - knob_radius,
            center_y - knob_radius,
            knob_center_x + knob_radius,
            center_y + knob_radius,
            fill=knob_color,
            outline=knob_color,
        )

    def _make_card(self, parent: tk.Misc) -> tk.Frame:
        return tk.Frame(
            parent,
            bg=self.colors["card"],
            bd=0,
            highlightthickness=1,
            highlightbackground=self.colors["border"],
        )

    def _make_segment_button(
        self,
        parent: tk.Misc,
        text: str,
        command: Any,
    ) -> tk.Button:
        button = tk.Button(
            parent,
            text=text,
            command=command,
            cursor="hand2",
            relief="flat",
            bd=0,
            padx=16,
            pady=10,
            font=self.fonts["mode"],
            highlightthickness=1,
            highlightbackground=self.colors["border"],
            activeforeground=self.colors["white"],
        )
        button.bind("<ButtonRelease-1>", self._on_control_button_release, add="+")
        return button

    def _make_soft_button(
        self,
        parent: tk.Misc,
        text: str,
        command: Any,
    ) -> tk.Button:
        button = tk.Button(
            parent,
            text=text,
            command=command,
            cursor="hand2",
            relief="flat",
            bd=0,
            padx=14,
            pady=9,
            font=self.fonts["body_bold"],
            highlightthickness=1,
            highlightbackground=self.colors["border"],
        )
        button.bind("<ButtonRelease-1>", self._on_control_button_release, add="+")
        return button

    def _on_control_button_release(self, _event: tk.Event | None = None) -> None:
        self._schedule_control_ui_refresh()

    def _schedule_control_ui_refresh(self) -> None:
        if self._closed:
            return

        if self._control_refresh_after_id is not None:
            try:
                self.root.after_cancel(self._control_refresh_after_id)
            except Exception:
                pass
            self._control_refresh_after_id = None

        if self._control_refresh_tail_after_id is not None:
            try:
                self.root.after_cancel(self._control_refresh_tail_after_id)
            except Exception:
                pass
            self._control_refresh_tail_after_id = None

        self._control_refresh_after_id = self.root.after_idle(self._flush_control_ui_idle)
        self._control_refresh_tail_after_id = self.root.after(90, self._flush_control_ui_tail)

    def _flush_control_ui_idle(self) -> None:
        self._control_refresh_after_id = None
        self._refresh_control_ui_passive()

    def _flush_control_ui_tail(self) -> None:
        self._control_refresh_tail_after_id = None
        self._refresh_control_ui_passive()

    def _refresh_control_ui_passive(self) -> None:
        if self._closed:
            return
        self._refresh_control_state()
        self._refresh_dashboard()

    def _set_mode_button_style(self, button: tk.Button, active: bool) -> None:
        if active:
            button.configure(
                bg=self.colors["accent"],
                fg=self.colors["white"],
                activebackground=self.colors["accent_dark"],
                highlightbackground=self.colors["accent"],
            )
        else:
            button.configure(
                bg=self.colors["surface"],
                fg=self.colors["text"],
                activebackground=self.colors["surface"],
                highlightbackground=self.colors["border"],
            )

    def _set_soft_button_style(self, button: tk.Button, active: bool, tone: str = "accent") -> None:
        if tone == "success":
            active_bg = self.colors["success"]
            active_fg = self.colors["white"]
            active_border = self.colors["success"]
            active_pressed = self.colors["success"]
        else:
            active_bg = self.colors["accent"]
            active_fg = self.colors["white"]
            active_border = self.colors["accent"]
            active_pressed = self.colors["accent_dark"]

        if active:
            button.configure(
                bg=active_bg,
                fg=active_fg,
                activebackground=active_pressed,
                activeforeground=active_fg,
                highlightbackground=active_border,
            )
        else:
            button.configure(
                bg=self.colors["card"],
                fg=self.colors["text"],
                activebackground=self.colors["surface"],
                activeforeground=self.colors["text"],
                highlightbackground=self.colors["border"],
            )

    def _build_layout(self) -> None:
        self._mode_buttons = {}
        self._profile_buttons = {}
        self._detail_buttons = {}
        self._prediction_rows = []
        self._video_image_id = None
        self.theme_switch_canvas = None
        self.theme_light_label = None
        self.theme_dark_label = None
        self.sidebar_canvas = None
        self.sidebar_scrollbar = None
        self.sidebar_inner = None
        self._sidebar_window_id = None
        self._sidebar_sync_after_id = None

        header = tk.Frame(
            self.root,
            bg=self.colors["surface"],
            bd=0,
            highlightthickness=1,
            highlightbackground=self.colors["border"],
        )
        header.pack(fill="x", padx=24, pady=(20, 16))

        brand = tk.Frame(header, bg=self.colors["surface"])
        brand.pack(side="left", padx=24, pady=20)
        tk.Label(
            brand,
            text="Prekladač posunkov s umelou inteligenciou",
            bg=self.colors["surface"],
            fg=self.colors["text"],
            font=self.fonts["title"],
        ).pack(anchor="w")
        tk.Label(
            brand,
            text="Automatický preklad posunkov pomocou umelej inteligencie",
            bg=self.colors["surface"],
            fg=self.colors["muted"],
            font=self.fonts["subtitle"],
        ).pack(anchor="w", pady=(4, 0))

        header_right = tk.Frame(header, bg=self.colors["surface"])
        header_right.pack(side="right", padx=24, pady=18)

        theme_row = tk.Frame(header_right, bg=self.colors["surface"])
        theme_row.pack(anchor="e", pady=(0, 12))
        tk.Label(
            theme_row,
            text="Téma rozhrania",
            bg=self.colors["surface"],
            fg=self.colors["muted"],
            font=self.fonts["section"],
        ).pack(side="left", padx=(0, 12))
        self.theme_light_label = tk.Label(
            theme_row,
            text="Svetlá",
            bg=self.colors["surface"],
            fg=self.colors["switch_label"],
            font=self.fonts["subtitle"],
        )
        self.theme_light_label.pack(side="left", padx=(0, 8))
        self.theme_switch_canvas = tk.Canvas(
            theme_row,
            width=58,
            height=28,
            bg=self.colors["surface"],
            highlightthickness=0,
            bd=0,
            cursor="hand2",
        )
        self.theme_switch_canvas.pack(side="left")
        self.theme_switch_canvas.bind("<Button-1>", lambda event: self._toggle_theme())
        self.theme_dark_label = tk.Label(
            theme_row,
            text="Tmavá",
            bg=self.colors["surface"],
            fg=self.colors["switch_label"],
            font=self.fonts["subtitle"],
        )
        self.theme_dark_label.pack(side="left", padx=(8, 0))
        self._draw_theme_switch()

        tk.Label(
            header_right,
            text="Pracovný režim",
            bg=self.colors["surface"],
            fg=self.colors["muted"],
            font=self.fonts["section"],
        ).pack(anchor="e")

        mode_bar = tk.Frame(header_right, bg=self.colors["surface"])
        mode_bar.pack(anchor="e", pady=(8, 8))
        for mode_name in self.runtime.mode_order:
            button = self._make_segment_button(
                mode_bar,
                self.MODE_LABELS[mode_name],
                lambda value=mode_name: self._set_mode(value),
            )
            button.pack(side="left", padx=(0, 10) if mode_name != self.runtime.mode_order[-1] else 0)
            self._mode_buttons[mode_name] = button

        tk.Label(
            header_right,
            textvariable=self.header_meta_var,
            bg=self.colors["surface"],
            fg=self.colors["muted"],
            font=self.fonts["subtitle"],
        ).pack(anchor="e")

        body = tk.Frame(self.root, bg=self.colors["app_bg"])
        body.pack(fill="both", expand=True, padx=24, pady=(0, 16))
        body.grid_columnconfigure(0, weight=5, minsize=880)
        body.grid_columnconfigure(1, weight=2, minsize=380)
        body.grid_rowconfigure(0, weight=1)

        video_card = self._make_card(body)
        video_card.grid(row=0, column=0, sticky="nsew", padx=(0, 18))
        video_card.grid_columnconfigure(0, weight=1)
        video_card.grid_rowconfigure(1, weight=1)

        video_header = tk.Frame(video_card, bg=self.colors["card"])
        video_header.grid(row=0, column=0, sticky="ew", padx=18, pady=(18, 12))
        video_header.grid_columnconfigure(0, weight=1)

        video_header_left = tk.Frame(video_header, bg=self.colors["card"])
        video_header_left.grid(row=0, column=0, sticky="w")
        tk.Label(
            video_header_left,
            text="Obraz z kamery",
            bg=self.colors["card"],
            fg=self.colors["text"],
            font=self.fonts["body_bold"],
        ).pack(anchor="w")
        tk.Label(
            video_header_left,
            textvariable=self.video_meta_var,
            bg=self.colors["card"],
            fg=self.colors["muted"],
            font=self.fonts["subtitle"],
        ).pack(anchor="w", pady=(4, 0))

        video_header_right = tk.Frame(video_header, bg=self.colors["card"])
        video_header_right.grid(row=0, column=1, sticky="e")
        self.session_state_chip = tk.Label(
            video_header_right,
            textvariable=self.session_state_var,
            bg=self.colors["accent_soft"],
            fg=self.colors["accent"],
            font=self.fonts["chip"],
            padx=12,
            pady=6,
        )
        self.session_state_chip.pack(side="left", padx=(0, 8))
        self.live_chip = tk.Label(
            video_header_right,
            text="NAŽIVO",
            bg=self.colors["success_soft"],
            fg=self.colors["success"],
            font=self.fonts["chip"],
            padx=12,
            pady=6,
        )
        self.live_chip.pack(side="left")

        video_shell = tk.Frame(
            video_card,
            bg=self.colors["video_shell"],
            bd=0,
            highlightthickness=1,
            highlightbackground=self.colors["video_border"],
        )
        video_shell.grid(row=1, column=0, sticky="nsew", padx=18)
        video_shell.grid_rowconfigure(0, weight=1)
        video_shell.grid_columnconfigure(0, weight=1)

        self.video_canvas = tk.Canvas(
            video_shell,
            bg=self.colors["video_bg"],
            highlightthickness=0,
            bd=0,
        )
        self.video_canvas.grid(row=0, column=0, sticky="nsew")
        self.video_canvas.bind("<Configure>", lambda event: self._render_last_frame())

        subtitle_panel = tk.Frame(
            video_card,
            bg=self.colors["video_shell"],
            bd=0,
            highlightthickness=1,
            highlightbackground=self.colors["video_border"],
        )
        subtitle_panel.grid(row=2, column=0, sticky="ew", padx=18, pady=(14, 18))
        tk.Frame(subtitle_panel, bg=self.colors["accent"], height=3).pack(fill="x")
        subtitle_content = tk.Frame(subtitle_panel, bg=self.colors["video_shell"])
        subtitle_content.pack(fill="both", expand=True, padx=18, pady=16)

        subtitle_header = tk.Frame(subtitle_content, bg=self.colors["video_shell"])
        subtitle_header.pack(fill="x")
        tk.Label(
            subtitle_header,
            text="Titulky",
            bg=self.colors["video_shell"],
            fg=self.colors["muted_light"],
            font=self.fonts["section"],
        ).pack(side="left")
        tk.Label(
            subtitle_header,
            textvariable=self.subtitle_meta_var,
            bg=self.colors["video_shell"],
            fg=self.colors["muted_light"],
            font=self.fonts["subtitle"],
        ).pack(side="right")

        self.subtitle_label = tk.Label(
            subtitle_content,
            textvariable=self.subtitle_var,
            bg=self.colors["video_shell"],
            fg=self.colors["white"],
            font=self.fonts["subtitle_value"],
            justify="left",
            anchor="w",
            wraplength=1000,
        )
        self.subtitle_label.pack(fill="x", pady=(12, 0))

        sidebar_container = tk.Frame(body, bg=self.colors["app_bg"])
        sidebar_container.grid(row=0, column=1, sticky="nsew")
        sidebar_container.grid_rowconfigure(0, weight=1)
        sidebar_container.grid_columnconfigure(0, weight=1)

        self.sidebar_canvas = tk.Canvas(
            sidebar_container,
            bg=self.colors["app_bg"],
            highlightthickness=0,
            bd=0,
        )
        self.sidebar_canvas.grid(row=0, column=0, sticky="nsew")
        self.sidebar_scrollbar = tk.Scrollbar(
            sidebar_container,
            orient="vertical",
            command=self.sidebar_canvas.yview,
        )
        self.sidebar_scrollbar.grid(row=0, column=1, sticky="ns", padx=(8, 0))
        self.sidebar_canvas.configure(yscrollcommand=self.sidebar_scrollbar.set)

        sidebar = tk.Frame(self.sidebar_canvas, bg=self.colors["app_bg"])
        self.sidebar_inner = sidebar
        self._sidebar_window_id = self.sidebar_canvas.create_window((0, 0), window=sidebar, anchor="nw")
        self.sidebar_canvas.bind("<Configure>", self._on_sidebar_canvas_configure)
        self.sidebar_inner.bind("<Configure>", self._on_sidebar_inner_configure)
        sidebar.grid_columnconfigure(0, weight=1)

        current_card = self._make_card(sidebar)
        current_card.grid(row=0, column=0, sticky="ew", pady=(0, 12))
        self._build_current_card(current_card)

        telemetry_card = self._make_card(sidebar)
        telemetry_card.grid(row=1, column=0, sticky="ew", pady=(0, 12))
        self._build_telemetry_card(telemetry_card)

        self.predictions_card = self._make_card(sidebar)
        self.predictions_card.grid(row=2, column=0, sticky="ew", pady=(0, 12))
        self._build_predictions_card(self.predictions_card)

        controls_card = self._make_card(sidebar)
        controls_card.grid(row=3, column=0, sticky="ew")
        self._build_controls_card(controls_card)

        footer = tk.Frame(
            self.root,
            bg=self.colors["surface"],
            bd=0,
            highlightthickness=1,
            highlightbackground=self.colors["border"],
        )
        footer.pack(fill="x", padx=24, pady=(0, 22))
        tk.Label(
            footer,
            textvariable=self.status_var,
            bg=self.colors["surface"],
            fg=self.colors["text"],
            font=self.fonts["footer"],
            padx=18,
            pady=14,
        ).pack(side="left")
        tk.Label(
            footer,
            text="1–3 režimy  ·  T hlas  ·  R obnoviť  ·  Esc ukončiť",
            bg=self.colors["surface"],
            fg=self.colors["muted"],
            font=self.fonts["footer"],
            padx=18,
            pady=14,
        ).pack(side="right")

    def _build_current_card(self, parent: tk.Frame) -> None:
        body = tk.Frame(parent, bg=self.colors["card"])
        body.pack(fill="both", expand=True, padx=16, pady=16)
        tk.Label(
            body,
            text="Aktuálne rozpoznávanie",
            bg=self.colors["card"],
            fg=self.colors["muted"],
            font=self.fonts["section"],
        ).pack(anchor="w")
        self.current_word_label = tk.Label(
            body,
            textvariable=self.current_word_var,
            bg=self.colors["card"],
            fg=self.colors["text"],
            font=self.fonts["gesture"],
            anchor="w",
            justify="left",
            wraplength=320,
        )
        self.current_word_label.pack(fill="x", pady=(10, 4))
        tk.Label(
            body,
            textvariable=self.current_conf_var,
            bg=self.colors["card"],
            fg=self.colors["muted"],
            font=self.fonts["body"],
        ).pack(anchor="w")
        self.confidence_bar = tk.Canvas(body, height=10, bg=self.colors["card"], highlightthickness=0, bd=0)
        self.confidence_bar.pack(fill="x", pady=(8, 12))
        tk.Label(
            body,
            text="Stabilný výsledok",
            bg=self.colors["card"],
            fg=self.colors["muted"],
            font=self.fonts["section"],
        ).pack(anchor="w")
        tk.Label(
            body,
            textvariable=self.stable_word_var,
            bg=self.colors["card"],
            fg=self.colors["text"],
            font=self.fonts["body_bold"],
            anchor="w",
            justify="left",
            wraplength=320,
        ).pack(fill="x", pady=(6, 0))

    def _build_telemetry_card(self, parent: tk.Frame) -> None:
        body = tk.Frame(parent, bg=self.colors["card"])
        body.pack(fill="both", expand=True, padx=16, pady=16)
        tk.Label(
            body,
            text="Stav systému",
            bg=self.colors["card"],
            fg=self.colors["muted"],
            font=self.fonts["section"],
        ).grid(row=0, column=0, sticky="w", columnspan=2)

        metrics = [
            ("Ruky v zábere", "hands"),
            ("Spracovanie", "processing"),
            ("Vyhodnotenie", "latency"),
            ("Profil", "profile"),
            ("Hlasový výstup", "voice"),
            ("Kamera", "camera"),
            ("Zariadenie", "device"),
        ]
        for row_index, (title, key) in enumerate(metrics, start=1):
            tk.Label(
                body,
                text=title,
                bg=self.colors["card"],
                fg=self.colors["muted"],
                font=self.fonts["body"],
            ).grid(row=row_index, column=0, sticky="w", pady=(10, 0))
            tk.Label(
                body,
                textvariable=self.metric_vars[key],
                bg=self.colors["card"],
                fg=self.colors["text"],
                font=self.fonts["metric_value"],
            ).grid(row=row_index, column=1, sticky="e", pady=(10, 0))

        self.debug_label = tk.Label(
            body,
            textvariable=self.debug_var,
            bg=self.colors["card"],
            fg=self.colors["muted"],
            font=self.fonts["subtitle"],
            justify="left",
            anchor="w",
            wraplength=320,
        )
        self.debug_label.grid(row=len(metrics) + 1, column=0, columnspan=2, sticky="ew", pady=(12, 0))

    def _build_predictions_card(self, parent: tk.Frame) -> None:
        body = tk.Frame(parent, bg=self.colors["card"])
        body.pack(fill="both", expand=True, padx=16, pady=16)
        tk.Label(
            body,
            text="Najpravdepodobnejšie výsledky",
            bg=self.colors["card"],
            fg=self.colors["muted"],
            font=self.fonts["section"],
        ).pack(anchor="w")

        for _ in range(3):
            row_frame = tk.Frame(body, bg=self.colors["card"])
            row_frame.pack(fill="x", pady=(10, 0))
            label_var = tk.StringVar(value="Čakanie")
            conf_var = tk.StringVar(value="0%")
            tk.Label(
                row_frame,
                textvariable=label_var,
                bg=self.colors["card"],
                fg=self.colors["text"],
                font=self.fonts["body_bold"],
                anchor="w",
            ).pack(side="left")
            tk.Label(
                row_frame,
                textvariable=conf_var,
                bg=self.colors["card"],
                fg=self.colors["muted"],
                font=self.fonts["body"],
                anchor="e",
            ).pack(side="right")
            bar = tk.Canvas(body, height=8, bg=self.colors["card"], highlightthickness=0, bd=0)
            bar.pack(fill="x", pady=(6, 0))
            self._prediction_rows.append(
                {
                    "label_var": label_var,
                    "conf_var": conf_var,
                    "bar": bar,
                }
            )

    def _build_controls_card(self, parent: tk.Frame) -> None:
        body = tk.Frame(parent, bg=self.colors["card"])
        body.pack(fill="both", expand=True, padx=16, pady=16)
        tk.Label(
            body,
            text="Ovládanie",
            bg=self.colors["card"],
            fg=self.colors["muted"],
            font=self.fonts["section"],
        ).pack(anchor="w")

        self.tts_button = self._make_soft_button(body, "Hlasový výstup", self._toggle_tts)
        self.tts_button.pack(fill="x", pady=(12, 0))

        tk.Label(
            body,
            text="Profil spracovania",
            bg=self.colors["card"],
            fg=self.colors["muted"],
            font=self.fonts["section"],
        ).pack(anchor="w", pady=(14, 0))
        profile_row = tk.Frame(body, bg=self.colors["card"])
        profile_row.pack(fill="x", pady=(8, 0))
        for profile_name in self.runtime.profile_order:
            button = self._make_soft_button(
                profile_row,
                self.PROFILE_LABELS[profile_name],
                lambda value=profile_name: self._set_profile(value),
            )
            button.pack(side="left", expand=True, fill="x", padx=(0, 8) if profile_name != self.runtime.profile_order[-1] else 0)
            self._profile_buttons[profile_name] = button

        tk.Label(
            body,
            text="Úroveň podrobností",
            bg=self.colors["card"],
            fg=self.colors["muted"],
            font=self.fonts["section"],
        ).pack(anchor="w", pady=(14, 0))
        detail_row = tk.Frame(body, bg=self.colors["card"])
        detail_row.pack(fill="x", pady=(8, 0))
        detail_order = ["minimal", "normal", "debug"]
        for detail_name in detail_order:
            button = self._make_soft_button(
                detail_row,
                self.DETAIL_LABELS[detail_name],
                lambda value=detail_name: self._set_details(value),
            )
            button.pack(side="left", expand=True, fill="x", padx=(0, 8) if detail_name != detail_order[-1] else 0)
            self._detail_buttons[detail_name] = button

        self.reset_button = self._make_soft_button(body, "Obnoviť reláciu", self._reset_runtime)
        self.reset_button.pack(fill="x", pady=(16, 0))

    def _bind_shortcuts(self) -> None:
        self.root.bind("<Escape>", lambda event: self._on_close())
        self.root.bind("<KeyPress-q>", lambda event: self._on_close())
        self.root.bind("<KeyPress-Q>", lambda event: self._on_close())
        self.root.bind("<KeyPress-1>", lambda event: self._set_mode("voice_only"))
        self.root.bind("<KeyPress-2>", lambda event: self._set_mode("voice_and_subtitles"))
        self.root.bind("<KeyPress-3>", lambda event: self._set_mode("subtitles_only"))
        self.root.bind("<KeyPress-t>", lambda event: self._toggle_tts())
        self.root.bind("<KeyPress-T>", lambda event: self._toggle_tts())
        self.root.bind("<KeyPress-r>", lambda event: self._reset_runtime())
        self.root.bind("<KeyPress-R>", lambda event: self._reset_runtime())
        self.root.bind("<KeyPress-p>", lambda event: self._cycle_profile())
        self.root.bind("<KeyPress-P>", lambda event: self._cycle_profile())
        self.root.bind("<KeyPress-o>", lambda event: self._cycle_details())
        self.root.bind("<KeyPress-O>", lambda event: self._cycle_details())
        self.root.bind_all("<MouseWheel>", self._on_global_mousewheel, add="+")
        self.root.bind_all("<Button-4>", self._on_global_mousewheel, add="+")
        self.root.bind_all("<Button-5>", self._on_global_mousewheel, add="+")

    def _flush_control_ui(self) -> None:
        self._control_interaction_until = time.monotonic() + 0.08
        self._refresh_control_state()
        self._refresh_dashboard()
        self.root.update_idletasks()
        self._schedule_control_ui_refresh()

    def _set_mode(self, mode_name: str) -> None:
        self.runtime._switch_mode(mode_name)
        self._flush_control_ui()

    def _set_profile(self, profile_name: str) -> None:
        self.runtime._set_profile(profile_name)
        self._flush_control_ui()

    def _cycle_profile(self) -> None:
        self.runtime._cycle_profile()
        self._flush_control_ui()

    def _set_details(self, verbosity: str) -> None:
        self.runtime._set_panel_verbosity(verbosity)
        self._flush_control_ui()

    def _cycle_details(self) -> None:
        self.runtime._cycle_panel_verbosity()
        self._flush_control_ui()

    def _toggle_tts(self) -> None:
        self.runtime._toggle_tts()
        self._flush_control_ui()

    def _reset_runtime(self) -> None:
        self.runtime._reset_session()
        if self.theme_name != self._initial_theme_name:
            self._set_theme(self._initial_theme_name)
        self._last_detected_ratio = 0.0
        self._last_num_detected_hands = 0
        self.runtime._set_status("Relácia vymazaná a pôvodné nastavenia obnovené")
        self.runtime._log_event("runtime_state_reset")
        self._flush_control_ui()

    def _print_startup_banner(self) -> None:
        print("=" * 100)
        print("Prekladač posunkov v reálnom čase")
        print("=" * 100)
        print(f"Uložený model           : {self.runtime.checkpoint_path}")
        print(f"Model MediaPipe         : {self.runtime.model_path}")
        print(f"Cesta k písmu           : {self.runtime.font_path}")
        print(f"Zariadenie              : {self.runtime.device}")
        print(f"Rozhranie kamery        : {self._camera_backend_name}")
        print(f"Dĺžka tréningovej sekv. : {self.runtime.training_sequence_length}")
        print(f"Dĺžka zdrojovej sekv.   : {self.runtime.source_sequence_length}")
        print(f"Dĺžka pracovnej sekv.   : {self.runtime.working_sequence_length}")
        print(f"Min. snímok na odhad    : {self.runtime._required_prediction_frames()}")
        print(f"Min. snímok na potvrdenie: {self.runtime._required_visible_commit_frames()}")
        print(f"Snímky na uvoľnenie     : {self.runtime.profile.release_commit_frames}")
        print(f"Profil                  : {self.PROFILE_LABELS[self.runtime.profile.name]}")
        print(f"Režim                   : {self.MODE_LABELS[self.runtime.mode.name]}")
        print(f"Rozlíšenie spracovania  : {self.runtime.profile.process_width}x{self.runtime.profile.process_height}")
        print(f"Rozlíšenie zobrazenia   : {self.runtime.display_width}x{self.runtime.display_height}")
        print(f"Hlasový výstup zapnutý  : {'áno' if self.runtime.tts_enabled else 'nie'}")
        print("=" * 100)

    def _initialize_runtime(self) -> None:
        cap, backend_name = self.runtime._open_camera_with_fallback()
        if not cap.isOpened():
            raise RuntimeError(f"Nepodarilo sa otvoriť kameru s indexom {self.runtime.camera_index}")

        if self.runtime.camera_fourcc:
            fourcc_value = cv2.VideoWriter_fourcc(*self.runtime.camera_fourcc)
            cap.set(cv2.CAP_PROP_FOURCC, fourcc_value)
        if self.runtime.camera_width > 0:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.runtime.camera_width)
        if self.runtime.camera_height > 0:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.runtime.camera_height)
        if self.runtime.camera_fps > 0:
            cap.set(cv2.CAP_PROP_FPS, float(self.runtime.camera_fps))

        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass

        self._cap = cap
        self._camera_backend_name = backend_name
        self._actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self._actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._actual_fps_reported = float(cap.get(cv2.CAP_PROP_FPS))

        self._frame_reader = LatestFrameReader(cap)
        self._frame_reader.start()
        self._landmarker = mp.tasks.vision.HandLandmarker.create_from_options(self.runtime.options)
        self._app_start = time.perf_counter()
        self._print_startup_banner()

    def _status_expired(self) -> bool:
        return time.monotonic() > self.runtime.status_until

    def _processing_fps(self) -> float:
        if not self.runtime.loop_times_ms:
            return 0.0
        avg_loop_ms = float(sum(self.runtime.loop_times_ms) / len(self.runtime.loop_times_ms))
        return 1000.0 / avg_loop_ms if avg_loop_ms > 1e-6 else 0.0

    def _first_prediction_latency(self) -> float:
        proc_fps = self._processing_fps()
        if proc_fps <= 1e-6:
            return 0.0
        return self.runtime._required_prediction_frames() / proc_fps

    def _sidebar_scroll_active(self, now: float | None = None) -> bool:
        if now is None:
            now = time.monotonic()
        return now < self._sidebar_scroll_active_until

    def _should_refresh_dashboard_in_loop(self, now: float) -> bool:
        if not self._sidebar_scroll_active(now):
            return True
        refresh_interval_seconds = max(0.10, self.runtime.profile.panel_refresh_ms / 1000.0)
        return (now - self._last_dashboard_refresh_at) >= refresh_interval_seconds

    def _should_render_video_in_loop(self, now: float) -> bool:
        target_interval_seconds = 1.0 / 30.0
        if self._sidebar_scroll_active(now):
            target_interval_seconds = 1.0 / 16.0
        return (now - self._last_video_render_at) >= target_interval_seconds

    def _current_label_text(self) -> str:
        if self.runtime.current_best_label:
            return self.runtime._pretty_name(self.runtime.current_best_label)
        required_frames = self.runtime._required_prediction_frames()
        if len(self.runtime.normalized_feature_buffer) < required_frames:
            return (
                f"Príprava {len(self.runtime.normalized_feature_buffer)}"
                f"/{required_frames}"
            )
        if self.runtime.gesture_observed_frames < self.runtime._required_visible_commit_frames():
            return "Dokončite posunok"
        return "Čakanie na posunok"

    def _refresh_control_state(self) -> None:
        self.theme_value_var.set(self.THEME_LABELS[self.theme_name])
        self._draw_theme_switch()
        if self.theme_light_label is not None:
            self.theme_light_label.configure(
                bg=self.colors["surface"],
                fg=self.colors["switch_label_active"] if self.theme_name == "light" else self.colors["switch_label"],
            )
        if self.theme_dark_label is not None:
            self.theme_dark_label.configure(
                bg=self.colors["surface"],
                fg=self.colors["switch_label_active"] if self.theme_name == "dark" else self.colors["switch_label"],
            )

        for mode_name, button in self._mode_buttons.items():
            self._set_mode_button_style(button, mode_name == self.runtime.mode.name)

        for profile_name, button in self._profile_buttons.items():
            self._set_soft_button_style(button, profile_name == self.runtime.profile.name, tone="accent")

        for detail_name, button in self._detail_buttons.items():
            self._set_soft_button_style(button, detail_name == self.runtime.panel_verbosity, tone="accent")

        self.tts_button.configure(
            text="Hlasový výstup zapnutý" if self.runtime.tts_enabled else "Hlasový výstup vypnutý"
        )
        self._set_soft_button_style(self.tts_button, self.runtime.tts_enabled, tone="success")
        self._set_soft_button_style(self.reset_button, False, tone="accent")
        self.reset_button.configure(
            bg=self.colors["card"],
            fg=self.colors["text"],
            activebackground=self.colors["surface"],
            activeforeground=self.colors["text"],
        )

    def _refresh_dashboard(self) -> None:
        current_label = self._current_label_text()
        stable_label = (
            self.runtime._pretty_name(self.runtime.last_stable_label)
            if self.runtime.last_stable_label
            else "Stabilný výsledok zatiaľ nie je k dispozícii"
        )
        proc_fps = self._processing_fps()
        subtitle_text = self.runtime._current_subtitle_text()

        self.current_word_var.set(current_label)
        self.current_conf_var.set(f"Istota {self.runtime.current_best_conf:.0%}")
        self.stable_word_var.set(stable_label)
        self.metric_vars["hands"].set(f"{self._last_num_detected_hands} z 2 · {self._last_detected_ratio:.0%}")
        self.metric_vars["processing"].set(f"{proc_fps:.1f} FPS")
        self.metric_vars["latency"].set(f"{self.runtime.last_inference_ms:.1f} ms")
        self.metric_vars["profile"].set(self.PROFILE_LABELS[self.runtime.profile.name])
        self.metric_vars["voice"].set("Zapnuté" if self.runtime.tts_enabled else "Vypnuté")
        self.metric_vars["camera"].set(f"{self._actual_width}x{self._actual_height} · {self._camera_backend_name}")
        self.metric_vars["device"].set(str(self.runtime.device).upper())

        if self._status_expired():
            self.runtime.status_message = "Pripravené"
        self.status_var.set(self.runtime.status_message)
        self.header_meta_var.set(
            f"{self.MODE_LABELS[self.runtime.mode.name]} · "
            f"{self.PROFILE_LABELS[self.runtime.profile.name]} · "
            f"{'hlasový výstup zapnutý' if self.runtime.tts_enabled else 'hlasový výstup vypnutý'}"
        )
        self.video_meta_var.set(
            f"{self._actual_width}x{self._actual_height} · {self._camera_backend_name} · "
            f"{self._actual_fps_reported:.0f} FPS kamery"
        )

        if self._last_num_detected_hands > 0:
            self.session_state_var.set("Ruky v zábere")
            self.session_state_chip.configure(bg=self.colors["success_soft"], fg=self.colors["success"])
        else:
            self.session_state_var.set("Čakanie na posunok")
            self.session_state_chip.configure(bg=self.colors["accent_soft"], fg=self.colors["accent"])

        if self.runtime.mode.show_subtitles:
            self.subtitle_meta_var.set("Titulky sú zapnuté")
            self.subtitle_var.set(subtitle_text if subtitle_text else "Čakanie na stabilný preklad")
            self.subtitle_label.configure(fg=self.colors["white"])
        else:
            self.subtitle_meta_var.set("Titulky sú v tomto režime vypnuté")
            self.subtitle_var.set("V tomto režime je aktívny iba hlasový výstup")
            self.subtitle_label.configure(fg=self.colors["subtitle_disabled"])

        confidence_color = (
            self.colors["success"]
            if self.runtime.current_best_conf >= self.runtime.profile.confidence_threshold
            else self.colors["warning"]
        )
        self.current_word_label.configure(fg=confidence_color if self.runtime.current_best_label else self.colors["text"])
        self._paint_bar(self.confidence_bar, self.runtime.current_best_conf, confidence_color)

        for index, row in enumerate(self._prediction_rows):
            if index < len(self.runtime.current_top_predictions):
                label_id, conf = self.runtime.current_top_predictions[index]
                row["label_var"].set(self.runtime._pretty_name(label_id))
                row["conf_var"].set(f"{conf:.0%}")
                self._paint_bar(row["bar"], conf, self.colors["accent"])
            else:
                row["label_var"].set("Čakanie")
                row["conf_var"].set("0%")
                self._paint_bar(row["bar"], 0.0, self.colors["accent"])

        if self.runtime.panel_verbosity == "minimal":
            self.predictions_card.grid_remove()
            self.debug_label.grid_remove()
        else:
            self.predictions_card.grid()
            if self.runtime.panel_verbosity == "debug":
                self.debug_var.set(
                    f"Okno {len(self.runtime.normalized_feature_buffer)}/{self.runtime.working_sequence_length} · "
                    f"prvý výsledok ~{self._first_prediction_latency():.2f} s · "
                    f"bez rúk {self.runtime.no_hand_streak} snímok"
                )
                self.debug_label.grid()
            else:
                self.debug_label.grid_remove()

        subtitle_wrap = max(480, self.video_canvas.winfo_width() - 72)
        self.subtitle_label.configure(wraplength=subtitle_wrap)
        self.current_word_label.configure(wraplength=max(280, self.current_word_label.winfo_width()))
        self._last_dashboard_refresh_at = time.monotonic()

    def _paint_bar(self, canvas: tk.Canvas, value: float, fill_color: str) -> None:
        canvas.delete("all")
        width = max(1, canvas.winfo_width())
        height = max(1, canvas.winfo_height())
        clamped = max(0.0, min(1.0, float(value)))
        radius = height // 2
        canvas.create_rectangle(0, 0, width, height, fill=self.colors["track"], outline=self.colors["track"])
        if clamped <= 0.0:
            return
        fill_width = max(height, int(width * clamped))
        canvas.create_rectangle(0, 0, fill_width, height, fill=fill_color, outline=fill_color)
        if fill_width < width and radius > 0:
            canvas.create_rectangle(fill_width - radius, 0, fill_width, height, fill=fill_color, outline=fill_color)

    def _render_last_frame(self) -> None:
        if self.video_canvas is None:
            return
        if self._last_video_frame is not None:
            self._render_video_frame(self._last_video_frame)
        else:
            self._render_placeholder("Príprava kamery")

    def _compose_video_stage(self, frame: np.ndarray) -> np.ndarray:
        canvas_w = max(960, self.video_canvas.winfo_width())
        canvas_h = max(540, self.video_canvas.winfo_height())
        stage = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
        stage[:, :] = self._bgr("video_bg")

        pad = 18
        box_w = max(1, canvas_w - pad * 2)
        box_h = max(1, canvas_h - pad * 2)
        draw_rounded_rect_bgr(stage, pad, pad, pad + box_w, pad + box_h, 12, self._bgr("video_shell"))

        src_h, src_w = frame.shape[:2]
        scale = min(box_w / src_w, box_h / src_h)
        resized_w = max(1, int(src_w * scale))
        resized_h = max(1, int(src_h * scale))
        interpolation = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
        resized = cv2.resize(frame, (resized_w, resized_h), interpolation=interpolation)
        paste_x = pad + (box_w - resized_w) // 2
        paste_y = pad + (box_h - resized_h) // 2
        stage[paste_y:paste_y + resized_h, paste_x:paste_x + resized_w] = resized
        cv2.rectangle(
            stage,
            (paste_x, paste_y),
            (paste_x + resized_w, paste_y + resized_h),
            self._bgr("video_border"),
            1,
            cv2.LINE_AA,
        )

        overlay_items = [
            {
                "text": "NAŽIVO",
                "xy": (pad + 44, pad + 12),
                "font_size": 15,
                "fill": self._rgb("white"),
                "shadow": False,
            },
            {
                "text": f"{self._processing_fps():.1f} FPS · {self.runtime.last_inference_ms:.1f} ms",
                "xy": (canvas_w - 250, pad + 12),
                "font_size": 14,
                "fill": self._rgb("white"),
                "shadow": False,
            },
        ]
        draw_rounded_rect_bgr(stage, pad + 16, pad + 10, pad + 118, pad + 38, 10, self._bgr("success"))
        draw_rounded_rect_bgr(
            stage,
            canvas_w - 262,
            pad + 10,
            canvas_w - 16,
            pad + 38,
            10,
            self._bgr("video_border"),
        )
        cv2.circle(stage, (pad + 34, pad + 24), 5, self._bgr("white"), -1, cv2.LINE_AA)
        return render_unicode_texts(stage, overlay_items, self.runtime.font_path)

    def _render_video_frame(self, frame: np.ndarray) -> None:
        self._last_video_frame = frame.copy()
        stage = self._compose_video_stage(frame)
        image = Image.fromarray(cv2.cvtColor(stage, cv2.COLOR_BGR2RGB))
        photo = ImageTk.PhotoImage(image=image)
        self._video_photo = photo
        if self._video_image_id is None:
            self._video_image_id = self.video_canvas.create_image(0, 0, anchor="nw", image=photo)
        else:
            self.video_canvas.itemconfig(self._video_image_id, image=photo)
            self.video_canvas.coords(self._video_image_id, 0, 0)
        self._last_video_render_at = time.monotonic()

    def _render_placeholder(self, text: str) -> None:
        canvas_w = max(960, self.video_canvas.winfo_width())
        canvas_h = max(540, self.video_canvas.winfo_height())
        stage = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
        stage[:, :] = self._bgr("video_bg")
        items = [
            {
                "text": "Prekladač posunkov s umelou inteligenciou",
                "xy": (48, 56),
                "font_size": 24,
                "fill": self._rgb("white"),
                "shadow": False,
            },
            {
                "text": text,
                "xy": (48, 104),
                "font_size": 16,
                "fill": self._rgb("muted_light"),
                "shadow": False,
            },
        ]
        stage = render_unicode_texts(stage, items, self.runtime.font_path)
        image = Image.fromarray(cv2.cvtColor(stage, cv2.COLOR_BGR2RGB))
        photo = ImageTk.PhotoImage(image=image)
        self._video_photo = photo
        if self._video_image_id is None:
            self._video_image_id = self.video_canvas.create_image(0, 0, anchor="nw", image=photo)
        else:
            self.video_canvas.itemconfig(self._video_image_id, image=photo)
            self.video_canvas.coords(self._video_image_id, 0, 0)
        self._last_video_render_at = time.monotonic()

    def _process_next_frame(self) -> None:
        if self._closed:
            return

        loop_now = time.monotonic()
        if loop_now < self._control_interaction_until:
            if self._should_refresh_dashboard_in_loop(loop_now):
                self._refresh_dashboard()
            next_delay_ms = max(8, min(24, int((self._control_interaction_until - loop_now) * 1000)))
            self._loop_after_id = self.root.after(next_delay_ms, self._process_next_frame)
            return

        loop_start = time.perf_counter()
        if self._frame_reader is None or self._landmarker is None:
            return

        ok, frame, self._last_camera_frame_id = self._frame_reader.read_latest(
            last_seen_frame_id=self._last_camera_frame_id,
            timeout_seconds=0.03,
        )

        if ok and frame is not None:
            self._frame_index += 1
            frame = cv2.flip(frame, 1)
            process_frame = frame

            if (
                self.runtime.profile.process_width > 0
                and self.runtime.profile.process_height > 0
                and (
                    frame.shape[1] != self.runtime.profile.process_width
                    or frame.shape[0] != self.runtime.profile.process_height
                )
            ):
                process_frame = cv2.resize(
                    frame,
                    (self.runtime.profile.process_width, self.runtime.profile.process_height),
                    interpolation=cv2.INTER_AREA,
                )

            rgb_frame = cv2.cvtColor(process_frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            timestamp_ms = int((time.perf_counter() - self._app_start) * 1000)
            result = self._landmarker.detect_for_video(mp_image, timestamp_ms)

            feature_vector, num_detected_hands = self.runtime._build_feature_vector(result)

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
                    font_path=self.runtime.font_path,
                )

            normalized_frame = normalize_frame(feature_vector)
            self.runtime.normalized_feature_buffer.append(normalized_frame)
            self.runtime.hands_buffer.append(num_detected_hands)
            self._last_num_detected_hands = num_detected_hands

            if num_detected_hands > 0:
                self.runtime.no_hand_streak = 0
                self.runtime.gesture_observed_frames += 1
            else:
                if self.runtime._handle_no_hand_frame():
                    self._last_detected_ratio = 0.0

            can_predict = len(self.runtime.normalized_feature_buffer) >= self.runtime._required_prediction_frames()
            if can_predict:
                detected_ratio = float(np.mean(np.asarray(self.runtime.hands_buffer) > 0))
                self._last_detected_ratio = detected_ratio
                if detected_ratio >= self.runtime.profile.min_detected_ratio:
                    if (self._frame_index - self.runtime.last_infer_frame_index) >= self.runtime.profile.inference_stride:
                        sequence = np.asarray(self.runtime.normalized_feature_buffer, dtype=np.float32)
                        best_label_id, best_conf, top_predictions, infer_ms = self.runtime._predict(sequence)
                        self.runtime.last_inference_ms = infer_ms
                        self.runtime.last_infer_frame_index = self._frame_index
                        self.runtime.current_best_label = best_label_id
                        self.runtime.current_best_conf = best_conf
                        self.runtime.current_top_predictions = top_predictions
                        commit_ready = self.runtime._update_stable_decision(best_label_id, best_conf)
                        if commit_ready:
                            self.runtime._commit_stable_label()

            loop_now = time.monotonic()
            if self._should_render_video_in_loop(loop_now):
                self._render_video_frame(frame)
        else:
            self.runtime._set_status("Žiadna nová snímka z kamery", seconds=1.0)

        loop_end = time.perf_counter()
        self.runtime.loop_times_ms.append((loop_end - loop_start) * 1000.0)
        ui_now = time.monotonic()
        if self._should_refresh_dashboard_in_loop(ui_now):
            self._refresh_dashboard()

        next_delay_ms = 12 if self._sidebar_scroll_active(ui_now) else 5
        self._loop_after_id = self.root.after(next_delay_ms, self._process_next_frame)

    def _release_runtime(self) -> None:
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            except Exception:
                pass
            self._landmarker = None

        if self._frame_reader is not None:
            self._frame_reader.close()
            self._frame_reader = None

        if self._cap is not None:
            self._cap.release()
            self._cap = None

        cv2.destroyAllWindows()
        self.runtime.logger.finalize("")
        self.runtime.speech_worker.close()

    def _on_close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for after_id_name in ("_control_refresh_after_id", "_control_refresh_tail_after_id", "_loop_after_id"):
            after_id = getattr(self, after_id_name, None)
            if after_id is None:
                continue
            try:
                self.root.after_cancel(after_id)
            except Exception:
                pass
            setattr(self, after_id_name, None)
        self._release_runtime()
        self.root.destroy()

    def run(self) -> None:
        try:
            self.root.update_idletasks()
            self._initialize_runtime()
        except Exception as exc:
            try:
                messagebox.showerror("Chyba pri spustení", str(exc), parent=self.root)
            except Exception:
                pass
            self._release_runtime()
            self.root.destroy()
            raise

        self._refresh_dashboard()
        self._loop_after_id = self.root.after(10, self._process_next_frame)
        self.root.mainloop()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prekladač posunkov v reálnom čase s tromi režimami."
    )
    parser.add_argument("--checkpoint", default="", help="Cesta k súboru best_model.pt")
    parser.add_argument("--model-path", default="", help="Cesta k súboru hand_landmarker.task")
    parser.add_argument("--font-path", default="", help="Cesta k písmu .ttf so slovenskou diakritikou")

    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--camera-width", type=int, default=1280)
    parser.add_argument("--camera-height", type=int, default=720)
    parser.add_argument("--camera-fps", type=float, default=30.0)
    parser.add_argument("--camera-fourcc", default="MJPG", help="Príklad: MJPG")
    parser.add_argument(
        "--camera-backend",
        choices=["auto", "any", "msmf", "dshow"],
        default="auto",
        help="Výber rozhrania kamery v systéme Windows",
    )

    parser.add_argument("--display-width", type=int, default=1920)
    parser.add_argument("--display-height", type=int, default=1080)

    parser.add_argument("--profile", choices=["max_speed", "balanced", "more_stable"], default="balanced")
    parser.add_argument(
        "--mode",
        choices=["voice_only", "voice_and_subtitles", "subtitles_only"],
        default="voice_and_subtitles",
    )
    parser.add_argument("--panel-verbosity", choices=["minimal", "normal", "debug"], default="normal")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")

    parser.add_argument("--working-sequence-length", type=int, default=12)
    parser.add_argument("--min-frames-before-predict", type=int, default=8)

    tts_group = parser.add_mutually_exclusive_group()
    tts_group.add_argument("--enable-tts", dest="enable_tts", action="store_true", default=True)
    tts_group.add_argument("--disable-tts", dest="enable_tts", action="store_false")

    parser.add_argument("--tts-cooldown", type=float, default=1.5)
    parser.add_argument("--tts-voice", default="sk-SK-ViktoriaNeural")
    parser.add_argument("--tts-rate", default="-10%")
    parser.add_argument("--tts-volume", default="+0%")
    parser.add_argument("--tts-pitch", default="+0Hz")

    return parser.parse_args()


def main() -> None:
    # Keep Slovak diagnostics readable when Windows redirects output to an IDE or pipe.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    args = parse_args()

    checkpoint_path = resolve_checkpoint_path(args.checkpoint)
    model_path = resolve_model_path(args.model_path)
    font_path = resolve_font_path(args.font_path)

    app = UnifiedRealtimeApp(
        checkpoint_path=checkpoint_path,
        model_path=model_path,
        font_path=font_path,
        camera_index=args.camera_index,
        camera_width=args.camera_width,
        camera_height=args.camera_height,
        camera_fps=args.camera_fps,
        camera_fourcc=args.camera_fourcc,
        camera_backend=args.camera_backend,
        display_width=args.display_width,
        display_height=args.display_height,
        panel_verbosity=args.panel_verbosity,
        profile_name=args.profile,
        mode_name=args.mode,
        device=args.device,
        working_sequence_length=args.working_sequence_length,
        min_frames_before_predict=args.min_frames_before_predict,
        enable_tts=args.enable_tts,
        tts_cooldown_seconds=args.tts_cooldown,
        tts_voice=args.tts_voice,
        tts_rate=args.tts_rate,
        tts_volume=args.tts_volume,
        tts_pitch=args.tts_pitch,
    )
    TkRuntimeShell(app).run()


if __name__ == "__main__":
    main()
