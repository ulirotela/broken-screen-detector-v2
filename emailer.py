"""Sends an alert email (with the photo attached).

Two ways, picked automatically from .env / environment variables:

1. Resend (HTTPS API). Use this on Render / Hugging Face: free hosting blocks SMTP ports.
     RESEND_API_KEY   key from resend.com
     ALERT_TO         who receives the alert (must be your Resend account email on the free plan)

2. Gmail SMTP (works on your own computer).
     SMTP_USER        your Gmail address
     SMTP_PASSWORD    a Gmail "app password"
     ALERT_TO         who receives the alert (defaults to SMTP_USER)
"""
import base64
import json
import os
import smtplib
import urllib.request
from email.message import EmailMessage

from dotenv import load_dotenv

load_dotenv()


def _use_resend() -> bool:
    return bool(os.getenv("RESEND_API_KEY") and os.getenv("ALERT_TO"))


def _use_smtp() -> bool:
    return bool(os.getenv("SMTP_USER") and os.getenv("SMTP_PASSWORD"))


def email_configured() -> bool:
    return _use_resend() or _use_smtp()


def _subject_and_body(label: str, confidence: float) -> tuple[str, str]:
    subject = f"Screen alert: {label.upper()} screen detected"
    body = (
        f"The screen detector classified the last photo as: {label.upper()} "
        f"(confidence {confidence:.0%}).\n\nThe photo is attached."
    )
    return subject, body


def _send_resend(label: str, confidence: float, image_bytes: bytes) -> bool:
    subject, body = _subject_and_body(label, confidence)
    payload = {
        "from": "Screen Detector <onboarding@resend.dev>",
        "to": [os.getenv("ALERT_TO")],
        "subject": subject,
        "text": body,
        "attachments": [
            {"filename": "screen.jpg", "content": base64.b64encode(image_bytes).decode()}
        ],
    }
    request = urllib.request.Request(
        "https://api.resend.com/emails",
        data=json.dumps(payload).encode(),
        headers={
            "Authorization": f"Bearer {os.getenv('RESEND_API_KEY')}",
            "Content-Type": "application/json",
            "User-Agent": "screen-detector/1.0",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=20):
        pass
    return True


def _send_smtp(label: str, confidence: float, image_bytes: bytes) -> bool:
    user = os.getenv("SMTP_USER")
    password = os.getenv("SMTP_PASSWORD")
    subject, body = _subject_and_body(label, confidence)

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = user
    msg["To"] = os.getenv("ALERT_TO") or user
    msg.set_content(body)
    msg.add_attachment(image_bytes, maintype="image", subtype="jpeg", filename="screen.jpg")

    with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
        smtp.login(user, password)
        smtp.send_message(msg)
    return True


def send_alert(label: str, confidence: float, image_bytes: bytes) -> bool:
    if not email_configured():
        print("Email not configured")
        return False
    try:
        if _use_resend():
            return _send_resend(label, confidence, image_bytes)
        return _send_smtp(label, confidence, image_bytes)
    except Exception as e:
        print(f"Email failed: {e}")
        return False
