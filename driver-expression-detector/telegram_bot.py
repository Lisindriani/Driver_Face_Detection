"""Telegram notification helper for driver expression alerts."""

from __future__ import annotations

from datetime import datetime

from telegram import Bot

from config import BOT_TOKEN, CHAT_ID


async def send_telegram_alert(expression: str, confidence: float) -> None:
    """Send a formatted Telegram alert message asynchronously."""
    if not BOT_TOKEN or not CHAT_ID:
        return

    emoji_map = {
        "angry": "😡",
        "drowsy": "😴",
        "sad": "😢",
    }

    emoji = emoji_map.get(expression, "⚠️")
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    message = (
        f"*Driver Expression Alert*\n"
        f"Expression: *{emoji} {expression.upper()}*\n"
        f"Confidence: *{confidence * 100:.2f}%*\n"
        f"Time: *{timestamp}*"
    )

    bot = Bot(token=BOT_TOKEN)
    await bot.send_message(chat_id=CHAT_ID, text=message, parse_mode="Markdown")
