import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import yaml

logger = logging.getLogger(__name__)


class AlertManager:
    """Sends SMS notifications via Twilio when fall or inactivity events are detected.

    Implements per-event cooldown to suppress repeated alerts for the same
    sustained incident. Credentials are loaded from configs/alerts.yaml.
    """

    SUPPORTED_EVENTS = {"fall", "near_fall", "inactivity"}

    def __init__(self, config_path: str = "configs/alerts.yaml", cooldown_seconds: float = 30.0):
        self._cooldown = cooldown_seconds
        self._last_sent: dict[str, float] = {}
        self._client = None
        self._cfg: dict = {}

        cfg_path = Path(config_path)
        if not cfg_path.exists():
            logger.warning(
                "Alert config not found at %s — alerts are disabled. "
                "Copy configs/alerts.yaml and fill in your Twilio credentials.",
                config_path,
            )
            return

        with open(cfg_path) as f:
            self._cfg = yaml.safe_load(f)

        self._init_twilio()

    def _init_twilio(self) -> None:
        twilio_cfg = self._cfg.get("twilio", {})
        sid = twilio_cfg.get("account_sid", "")
        token = twilio_cfg.get("auth_token", "")

        if not sid or sid.startswith("YOUR_"):
            logger.warning("Twilio credentials not configured — alerts are disabled.")
            return

        try:
            from twilio.rest import Client
            self._client = Client(sid, token)
            logger.info("Twilio client initialized")
        except ImportError:
            logger.error("twilio package not installed. Run: pip install twilio")
        except Exception as exc:
            logger.error("Twilio init failed: %s", exc)

    def send(self, event: str, extra_context: Optional[dict] = None) -> bool:
        """Send an SMS alert for the given event type.

        Args:
            event: One of 'fall', 'near_fall', 'inactivity'.
            extra_context: Optional dict merged into the message template.

        Returns:
            True if message was sent, False otherwise.
        """
        if event not in self.SUPPORTED_EVENTS:
            return False

        if self._client is None:
            logger.debug("Alert skipped (Twilio not configured): %s", event)
            return False

        now = time.time()
        if now - self._last_sent.get(event, 0) < self._cooldown:
            logger.debug("Alert suppressed by cooldown: %s", event)
            return False

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        templates = self._cfg.get("messages", {})
        context = {"timestamp": timestamp, "seconds": "5", **(extra_context or {})}

        template_key = {
            "fall": "fall_detected",
            "near_fall": "near_fall",
            "inactivity": "prolonged_inactivity",
        }[event]
        body = templates.get(template_key, f"ELDER WATCH: {event} detected at {timestamp}")

        try:
            body = body.format(**context)
        except KeyError:
            pass

        twilio_cfg = self._cfg.get("twilio", {})
        from_number = twilio_cfg.get("from_number", "")
        to_numbers = twilio_cfg.get("to_numbers", [])

        success = False
        for to_number in to_numbers:
            try:
                message = self._client.messages.create(
                    body=body,
                    from_=from_number,
                    to=to_number,
                )
                logger.info("SMS sent to %s (SID: %s)", to_number, message.sid)
                success = True
            except Exception as exc:
                logger.error("Failed to send SMS to %s: %s", to_number, exc)

        if success:
            self._last_sent[event] = now

        return success
