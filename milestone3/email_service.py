"""
SupportPilot Milestone 3 - SMTP Email Automation Service
-------------------------------------------------------
Sends resolution emails via SMTP STARTTLS for AUTO_RESOLVE tickets when a user
email is provided, with safe Demo Mode preview generation when SMTP credentials
are missing or placeholders.
"""

import os
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText


def _is_placeholder(value):
    if not value:
        return True
    lowered = value.strip().lower()
    placeholders = (
        "your-smtp",
        "your-email",
        "example.com",
        "helpdesk@company.com",
        "changeme",
        "placeholder",
    )
    return any(p in lowered for p in placeholders)


class EmailService:
    """Handles SMTP STARTTLS resolution email delivery with Demo Mode fallback."""

    def __init__(self):
        self.smtp_server = os.getenv("SMTP_SERVER", "").strip()
        try:
            self.smtp_port = int(os.getenv("SMTP_PORT", "587").strip() or 587)
        except ValueError:
            self.smtp_port = 587
        self.smtp_email = os.getenv("SMTP_EMAIL", "").strip()
        self.smtp_password = os.getenv("SMTP_PASSWORD", "").strip()

    @property
    def is_demo_mode(self):
        return (
            not self.smtp_server
            or _is_placeholder(self.smtp_email)
            or _is_placeholder(self.smtp_password)
        )

    def get_status(self):
        return {
            "mode": "demo" if self.is_demo_mode else "live",
            "connected": not self.is_demo_mode,
            "server": self.smtp_server if not self.is_demo_mode else "Simulated (Demo Mode)",
            "port": self.smtp_port,
        }

    @staticmethod
    def format_email_body(diagnosis, steps, confidence):
        category = diagnosis.get("category", "General IT Issue")
        numbered_steps = "\n".join(f"{idx}. {step}" for idx, step in enumerate(steps or [], start=1))
        return (
            "Hello,\n\n"
            "SupportPilot has analyzed your IT support request and identified a resolution.\n\n"
            f"Diagnosis Category: {category}\n"
            f"Resolution Confidence: {float(confidence):.2f}%\n\n"
            "Recommended Troubleshooting Steps:\n"
            f"{numbered_steps}\n\n"
            "If the issue persists after completing these steps, please reply to this message "
            "so an IT support engineer can assist you.\n\n"
            "Regards,\n"
            "SupportPilot Automated IT Helpdesk"
        )

    def send_resolution_email(self, recipient_email, diagnosis, steps, confidence):
        """Send resolution email via SMTP STARTTLS or generate a Demo Mode preview."""
        recipient = (recipient_email or "").strip()
        if not recipient:
            return {
                "success": True,
                "demo_mode": self.is_demo_mode,
                "delivered": False,
                "status": "Skipped (No Email)",
                "recipient": None,
                "subject": None,
                "preview": None,
                "message": "No user email was provided; email delivery was skipped.",
            }

        category = diagnosis.get("category", "General IT Issue")
        subject = f"[SupportPilot] Resolution Steps: {category} ({float(confidence):.2f}% confidence)"
        body = self.format_email_body(diagnosis, steps, confidence)

        if self.is_demo_mode:
            return {
                "success": True,
                "demo_mode": True,
                "delivered": False,
                "status": "Simulated (Demo Mode)",
                "recipient": recipient,
                "subject": subject,
                "preview": body,
                "message": (
                    f"Demo Mode active: simulated email preview generated for {recipient} "
                    "(no email was actually delivered)."
                ),
            }

        msg = MIMEMultipart()
        msg["From"] = self.smtp_email
        msg["To"] = recipient
        msg["Subject"] = subject
        msg.attach(MIMEText(body, "plain", "utf-8"))

        try:
            with smtplib.SMTP(self.smtp_server, self.smtp_port, timeout=10) as server:
                server.ehlo()
                server.starttls()
                server.ehlo()
                server.login(self.smtp_email, self.smtp_password)
                server.send_message(msg)
            return {
                "success": True,
                "demo_mode": False,
                "delivered": True,
                "status": "Sent",
                "recipient": recipient,
                "subject": subject,
                "preview": body,
                "message": f"Resolution email delivered to {recipient}.",
            }
        except Exception as exc:
            return {
                "success": False,
                "demo_mode": False,
                "delivered": False,
                "status": "Delivery Failed",
                "recipient": recipient,
                "subject": subject,
                "preview": body,
                "message": f"SMTP delivery failed: {exc}",
            }
