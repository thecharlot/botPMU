"""
Envoi de notifications — Telegram et Email.
"""

import logging
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)


def _load_notif_config() -> dict:
    """
    Charge la config notifications.
    Priorité : config.local.yaml (secrets) > settings.yaml (défauts).
    Même pattern que le bot_trading_US.
    """
    config_dir = Path(__file__).resolve().parents[2] / "config"
    default = {"enabled": False, "telegram": {}, "email": {}}

    # Charger settings.yaml (défauts)
    settings_path = config_dir / "settings.yaml"
    if settings_path.exists():
        with open(settings_path) as f:
            cfg = yaml.safe_load(f)
        result = {**default, **cfg.get("notifications", {})}
    else:
        result = default

    # Charger config.local.yaml (secrets — prioritaire)
    local_path = config_dir / "config.local.yaml"
    if local_path.exists():
        with open(local_path) as f:
            local_cfg = yaml.safe_load(f) or {}

        # Merger telegram
        if "telegram" in local_cfg:
            result["telegram"] = {**result.get("telegram", {}), **local_cfg["telegram"]}
            # Si le local a enabled, ça surcharge
            if local_cfg["telegram"].get("enabled") is not None:
                result["enabled"] = local_cfg["telegram"]["enabled"]

        # Merger email
        if "email" in local_cfg:
            result["email"] = {**result.get("email", {}), **local_cfg["email"]}

    return result


# ──────────────────────────────────────────────
# Telegram
# ──────────────────────────────────────────────

def send_telegram(report: str, config: dict | None = None) -> bool:
    """
    Envoie le rapport via Telegram Bot API.

    Nécessite un bot_token et un chat_id dans la config.
    Pour les créer :
    1. Parler à @BotFather sur Telegram → /newbot → copier le token
    2. Envoyer un message à ton bot
    3. Ouvrir https://api.telegram.org/bot<TOKEN>/getUpdates → copier le chat_id
    """
    import requests

    if config is None:
        config = _load_notif_config().get("telegram", {})

    token = config.get("bot_token")
    chat_id = config.get("chat_id")

    if not token or not chat_id:
        logger.warning("Telegram non configuré (bot_token ou chat_id manquant)")
        return False

    url = f"https://api.telegram.org/bot{token}/sendMessage"

    # Telegram a une limite de 4096 caractères par message
    # On découpe si nécessaire
    max_len = 4000
    chunks = [report[i:i + max_len] for i in range(0, len(report), max_len)]

    for chunk in chunks:
        payload = {
            "chat_id": chat_id,
            "text": chunk,
            "parse_mode": "Markdown",
            "disable_web_page_preview": True,
        }
        try:
            resp = requests.post(url, json=payload, timeout=30)
            if resp.status_code != 200:
                logger.error(f"Erreur Telegram : {resp.status_code} — {resp.text}")
                return False
        except Exception as e:
            logger.error(f"Erreur envoi Telegram : {e}")
            return False

    logger.info("Rapport envoyé via Telegram")
    return True


# ──────────────────────────────────────────────
# Email
# ──────────────────────────────────────────────

def send_email(report: str, subject: str = "PMU Bot — Rapport quotidien", config: dict | None = None) -> bool:
    """
    Envoie le rapport par email via SMTP.
    """
    if config is None:
        config = _load_notif_config().get("email", {})

    host = config.get("smtp_host")
    port = config.get("smtp_port", 587)
    username = config.get("username")
    password = config.get("password")
    to_addr = config.get("to")

    if not all([host, username, password, to_addr]):
        logger.warning("Email non configuré (champs manquants)")
        return False

    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = username
    msg["To"] = to_addr

    # Version texte brut
    msg.attach(MIMEText(report, "plain", "utf-8"))

    # Version HTML (Markdown → HTML basique)
    html = _markdown_to_basic_html(report)
    msg.attach(MIMEText(html, "html", "utf-8"))

    try:
        with smtplib.SMTP(host, port) as server:
            server.starttls()
            server.login(username, password)
            server.send_message(msg)
        logger.info(f"Rapport envoyé par email à {to_addr}")
        return True
    except Exception as e:
        logger.error(f"Erreur envoi email : {e}")
        return False


def _markdown_to_basic_html(md: str) -> str:
    """Conversion Markdown → HTML très basique."""
    import re

    html = md
    # Titres
    html = re.sub(r"^### (.+)$", r"<h3>\1</h3>", html, flags=re.MULTILINE)
    html = re.sub(r"^## (.+)$", r"<h2>\1</h2>", html, flags=re.MULTILINE)
    html = re.sub(r"^# (.+)$", r"<h1>\1</h1>", html, flags=re.MULTILINE)
    # Gras
    html = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", html)
    # Italique
    html = re.sub(r"\*(.+?)\*", r"<em>\1</em>", html)
    # Listes
    html = re.sub(r"^- (.+)$", r"<li>\1</li>", html, flags=re.MULTILINE)
    # Lignes horizontales
    html = html.replace("---", "<hr>")
    # Retours à la ligne
    html = html.replace("\n", "<br>\n")

    return f"<html><body style='font-family: monospace;'>{html}</body></html>"


# ──────────────────────────────────────────────
# Dispatch
# ──────────────────────────────────────────────

def send_notifications(report: str, subject: str = "PMU Bot — Rapport quotidien"):
    """
    Envoie le rapport via tous les canaux configurés.
    """
    config = _load_notif_config()

    if not config.get("enabled", False):
        logger.info("Notifications désactivées dans la config")
        return

    results = {}

    # Telegram
    tg_config = config.get("telegram", {})
    if tg_config.get("bot_token") and tg_config.get("chat_id"):
        results["telegram"] = send_telegram(report, tg_config)

    # Email
    email_config = config.get("email", {})
    if email_config.get("smtp_host") and email_config.get("to"):
        results["email"] = send_email(report, subject, email_config)

    if not results:
        logger.info("Aucun canal de notification configuré")

    return results
