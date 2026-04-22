"""Centralized configuration values for the driver expression detector."""

CONFIDENCE_THRESHOLD = 0.30
ALERT_COOLDOWN = 30  # seconds
BOT_TOKEN = ""  # Telegram bot token placeholder
CHAT_ID = ""  # Telegram chat ID placeholder
CLASS_NAMES = ["angry", "drowsy", "sad"]
MODEL_PATH = "weights/best.pt"
ALARM_SOUND_PATH = "sounds/alarm.wav"
