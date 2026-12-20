# ============================================================
#   AI Gold Empire - Telegram Alerts
# ============================================================

import logging
import requests
import config

logger = logging.getLogger(__name__)


def send_telegram_message(message: str) -> None:
    if not getattr(config, "TELEGRAM_ENABLED", False):
        return
    token = getattr(config, "TELEGRAM_BOT_TOKEN", "")
    chat_id = getattr(config, "TELEGRAM_CHAT_ID", "")
    if not token or not chat_id:
        return
    try:
        resp = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            data={"chat_id": chat_id, "text": message, "parse_mode": "HTML"},
            timeout=10,
        )
        if not resp.json().get("ok"):
            logger.error(f"Telegram API error: {resp.text}")
    except Exception as e:
        logger.error(f"Telegram send error: {e}")
