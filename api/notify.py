"""Phase 8c: email alerts (optional).

Off unless these are set in .env:
    FG_SMTP_HOST=smtp.gmail.com     FG_SMTP_PORT=587
    FG_SMTP_USER=you@example.com    FG_SMTP_PASSWORD=<app password>
    FG_ALERT_EMAIL_TO=you@example.com[,second@example.com]
    FG_ALERT_EMAIL_FROM=FedGuard <you@example.com>     (optional, defaults to FG_SMTP_USER)

Emails are sent for: a bank's update flagged as an attack (once per bank per run), a bank
reporting that the model it received failed its checksum, and a run that failed.
Sending happens in a background thread; a mail problem never affects training.
Gmail needs an "app password" (Google account -> Security -> App passwords).
"""

from __future__ import annotations

import os
import smtplib
import threading
from email.message import EmailMessage


def configured() -> bool:
    return bool(os.environ.get("FG_SMTP_HOST") and os.environ.get("FG_ALERT_EMAIL_TO"))


def _send(subject: str, body: str) -> None:
    try:
        msg = EmailMessage()
        msg["Subject"] = f"[FedGuard] {subject}"
        msg["From"] = os.environ.get("FG_ALERT_EMAIL_FROM") or os.environ.get("FG_SMTP_USER", "fedguard@localhost")
        msg["To"] = os.environ["FG_ALERT_EMAIL_TO"]
        msg.set_content(body + "\n\nOpen the dashboard for details.\n-- FedGuard")
        port = int(os.environ.get("FG_SMTP_PORT", 587))
        with smtplib.SMTP(os.environ["FG_SMTP_HOST"], port, timeout=15) as s:
            if port != 25:
                s.starttls()
            if os.environ.get("FG_SMTP_USER"):
                s.login(os.environ["FG_SMTP_USER"], os.environ.get("FG_SMTP_PASSWORD", ""))
            s.send_message(msg)
        print(f"   [email] sent: {subject}", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"   [email] could not send '{subject}': {exc.__class__.__name__}: {exc}", flush=True)


def send(subject: str, body: str, wait: bool = False) -> bool:
    if not configured():
        return False
    t = threading.Thread(target=_send, args=(subject, body), daemon=False)
    t.start()
    if wait:
        t.join()
    return True
