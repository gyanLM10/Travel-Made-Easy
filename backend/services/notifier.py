from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import smtplib
from email.message import EmailMessage
from typing import Any

import httpx

from backend.core.config import get_settings
from backend.core.logging import get_logger
from backend.core.metrics import metrics

logger = get_logger(__name__)


def sign_webhook_payload(payload_bytes: bytes, secret: str) -> str:
    digest = hmac.new(secret.encode("utf-8"), payload_bytes, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


class NotificationDispatcher:
    """Dispatches notifications across Email (SMTP/Mailpit) and HMAC-signed Webhooks."""

    async def send_email(self, recipient: str, subject: str, body: str) -> None:
        settings = get_settings()

        def _send_sync() -> None:
            msg = EmailMessage()
            msg["From"] = settings.smtp_from_email
            msg["To"] = recipient
            msg["Subject"] = subject
            msg.set_content(body)

            with smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=10) as server:
                if settings.smtp_use_tls:
                    server.starttls()
                if settings.smtp_username and settings.smtp_password:
                    server.login(settings.smtp_username, settings.smtp_password)
                server.send_message(msg)

        await asyncio.to_thread(_send_sync)
        metrics.inc("tme_notifications_sent_total", channel="email", status="success")
        logger.info(f"Sent email notification to {recipient}: {subject}")

    async def send_webhook(
        self,
        webhook_url: str,
        payload: dict[str, Any],
        secret: str | None = None,
    ) -> None:
        body_bytes = json.dumps(payload, default=str).encode("utf-8")
        headers = {"Content-Type": "application/json", "X-TME-Event": str(payload.get("event_type", "unknown"))}
        if secret:
            headers["X-TME-Signature"] = sign_webhook_payload(body_bytes, secret)

        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(webhook_url, content=body_bytes, headers=headers)
            resp.raise_for_status()

        metrics.inc("tme_notifications_sent_total", channel="webhook", status="success")
        logger.info(f"Sent webhook notification to {webhook_url}")
