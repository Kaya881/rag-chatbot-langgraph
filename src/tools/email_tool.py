"""Real email sending tool using SMTP with secure environment-based credentials."""

import logging
import re
import smtplib
from email.mime.text import MIMEText
from langchain_core.tools import tool
from src.config import config

logger = logging.getLogger("rag_chatbot.email")


def _is_valid_email(address: str) -> bool:
    pattern = r"^[^@\s]+@[^@\s]+\.[^@\s]+$"
    return bool(re.match(pattern, address or ""))


@tool
def send_email(to_address: str, subject: str, body: str) -> str:
    """Send an email when the user explicitly requests it."""
    if not to_address or not _is_valid_email(to_address):
        return "Email sending failed: the recipient address is invalid."

    if not config.SMTP_USERNAME or not config.SMTP_PASSWORD:
        logger.warning("Email credentials are missing")
        return "Email sending failed: SMTP credentials are not configured."

    try:
        sender = config.SMTP_SENDER or config.SMTP_USERNAME
        message = MIMEText(body or "")
        message["Subject"] = subject or "(No subject)"
        message["From"] = sender
        message["To"] = to_address

        logger.debug(
            "Connecting to SMTP host=%s port=%s use_ssl=%s use_tls=%s sender=%s",
            config.SMTP_HOST,
            config.SMTP_PORT,
            config.SMTP_USE_SSL,
            config.SMTP_USE_TLS,
            sender,
        )

        if config.SMTP_USE_SSL:
            server = smtplib.SMTP_SSL(config.SMTP_HOST, config.SMTP_PORT, timeout=config.SMTP_TIMEOUT)
        else:
            server = smtplib.SMTP(config.SMTP_HOST, config.SMTP_PORT, timeout=config.SMTP_TIMEOUT)
            server.ehlo()
            if config.SMTP_USE_TLS:
                server.starttls()
                server.ehlo()

        with server:
            server.login(config.SMTP_USERNAME, config.SMTP_PASSWORD)
            server.sendmail(sender, [to_address], message.as_string())

        logger.info("Email sent successfully to %s from %s", to_address, sender)
        return f"Email sent successfully to {to_address}."
    except smtplib.SMTPAuthenticationError as exc:
        logger.warning("Email authentication failed for %s: %s", to_address, exc)
        return "Email sending failed: SMTP authentication failed. Check your credentials."
    except (smtplib.SMTPConnectError, smtplib.SMTPRecipientsRefused, smtplib.SMTPException, OSError) as exc:
        logger.warning("Email delivery failed for %s: %s", to_address, exc)
        return f"Email sending failed: a network or SMTP error occurred ({exc})."
    except TimeoutError as exc:
        logger.warning("Email sending timed out for %s: %s", to_address, exc)
        return "Email sending failed: the operation timed out."
    except Exception as exc:
        logger.exception("Unexpected email sending error for %s", to_address)
        return f"Email sending failed: {exc}"