"""Driver expression detector core logic."""

from __future__ import annotations

import asyncio
import os
import time
from typing import Dict, Tuple

import cv2
import pygame
from ultralytics import YOLO

from config import (
    ALERT_COOLDOWN,
    ALARM_SOUND_PATH,
    CLASS_NAMES,
    CONFIDENCE_THRESHOLD,
    MODEL_PATH,
)
from telegram_bot import send_telegram_alert


class DriverMonitor:
    """Real-time expression monitor based on a YOLOv8 model."""

    def __init__(self) -> None:
        model_to_load = MODEL_PATH if os.path.exists(MODEL_PATH) else "yolov8n.pt"
        self.model = YOLO(model_to_load)
        self.last_alert_time = {class_name: 0.0 for class_name in CLASS_NAMES}
        self._audio_ready = False
        self._init_audio()

    def _init_audio(self) -> None:
        """Initialize pygame mixer once if an alarm file is available."""
        if not os.path.exists(ALARM_SOUND_PATH):
            return

        try:
            pygame.mixer.init()
            self._audio_ready = True
        except pygame.error:
            self._audio_ready = False

    def process_frame(self, frame) -> Tuple[Dict[str, float], str, float]:
        """Run inference, draw bounding boxes, and return class confidences."""
        class_confidences = {class_name: 0.0 for class_name in CLASS_NAMES}

        color_map = {
            "angry":  (0, 0, 255),
            "drowsy": (0, 165, 255),
            "sad":    (255, 0, 0),
        }

        results = self.model(frame, verbose=False)
        if not results:
            return class_confidences, "none", 0.0

        for result in results:
            if result.boxes is None:
                continue

            for box in result.boxes:
                class_index = int(box.cls[0])
                confidence = float(box.conf[0])

                if not (0 <= class_index < len(CLASS_NAMES)):
                    continue

                class_name = CLASS_NAMES[class_index]
                class_confidences[class_name] = max(
                    class_confidences[class_name], confidence
                )

                if confidence < CONFIDENCE_THRESHOLD:
                    continue

                # Draw bounding box
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                color = color_map.get(class_name, (255, 255, 255))
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                label = f"{class_name.upper()} {confidence:.3f}"
                label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                lw, lh = label_size
                # Background pill behind label
                cv2.rectangle(frame, (x1, y1 - lh - 10), (x1 + lw + 8, y1), color, -1)
                cv2.putText(
                    frame,
                    label,
                    (x1 + 4, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

        dominant_expression = max(class_confidences, key=class_confidences.get)
        dominant_confidence = class_confidences[dominant_expression]

        if dominant_confidence >= CONFIDENCE_THRESHOLD:
            self.trigger_alert(dominant_expression, dominant_confidence)

        return class_confidences, dominant_expression, dominant_confidence

    def trigger_alert(self, expression: str, confidence: float) -> None:
        """Trigger local and remote alerts using per-expression cooldown."""
        current_time = time.time()
        elapsed_time = current_time - self.last_alert_time[expression]
        if elapsed_time < ALERT_COOLDOWN:
            return

        self.last_alert_time[expression] = current_time

        # Play alarm only for drowsiness events.
        if expression == "drowsy" and self._audio_ready:
            try:
                pygame.mixer.music.load(ALARM_SOUND_PATH)
                pygame.mixer.music.play()
            except pygame.error:
                pass

        # Send Telegram alert from sync context using an event loop.
        try:
            asyncio.run(send_telegram_alert(expression, confidence))
        except RuntimeError:
            loop = asyncio.new_event_loop()
            try:
                loop.run_until_complete(send_telegram_alert(expression, confidence))
            finally:
                loop.close()

    def draw_ui(
        self,
        frame,
        class_confidences: Dict[str, float],
        dominant: str,
        dominant_conf: float,
    ):
        """Draw confidence bars and status text on top of the frame."""
        color_map = {
            "angry": (0, 0, 255),
            "drowsy": (0, 165, 255),
            "sad": (255, 0, 0),
        }

        frame_height, frame_width = frame.shape[:2]
        bar_x = 20
        bar_y_start = 20
        bar_width = 280
        bar_height = 24
        bar_gap = 16

        for index, class_name in enumerate(CLASS_NAMES):
            y = bar_y_start + index * (bar_height + bar_gap)
            confidence = class_confidences.get(class_name, 0.0)
            filled_width = int(bar_width * confidence)
            color = color_map[class_name]

            cv2.rectangle(frame, (bar_x, y), (bar_x + bar_width, y + bar_height), (50, 50, 50), 2)
            cv2.rectangle(frame, (bar_x, y), (bar_x + filled_width, y + bar_height), color, -1)
            cv2.putText(
                frame,
                f"{class_name.upper()}: {confidence:.3f}",
                (bar_x + 8, y + bar_height - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        if dominant_conf >= CONFIDENCE_THRESHOLD:
            status_text = f"STATUS: {dominant.upper()} ({dominant_conf:.3f})"
            status_color = color_map.get(dominant, (255, 255, 255))
        else:
            status_text = "STATUS: NORMAL"
            status_color = (0, 255, 0)

        cv2.rectangle(
            frame,
            (0, frame_height - 42),
            (frame_width, frame_height),
            (20, 20, 20),
            -1,
        )
        cv2.putText(
            frame,
            status_text,
            (20, frame_height - 14),
            cv2.FONT_HERSHEY_DUPLEX,
            0.8,
            status_color,
            2,
            cv2.LINE_AA,
        )

        return frame
