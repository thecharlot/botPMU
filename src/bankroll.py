"""
Gestion de la bankroll — suivi automatique + synchro Telegram.
"""

import json
import logging
from datetime import date
from pathlib import Path

logger = logging.getLogger(__name__)

BANKROLL_FILE = Path(__file__).resolve().parents[1] / "data" / "bankroll.json"


def _load() -> dict:
    if BANKROLL_FILE.exists():
        with open(BANKROLL_FILE) as f:
            return json.load(f)
    return {"bankroll": 50.0, "initial": 50.0, "last_updated": "", "history": []}


def _save(data: dict):
    with open(BANKROLL_FILE, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def get_bankroll() -> float:
    """Retourne la bankroll actuelle."""
    return _load()["bankroll"]


def set_bankroll(amount: float, reason: str = "synchro manuelle"):
    """Met à jour la bankroll (ex: synchro Telegram)."""
    data = _load()
    old = data["bankroll"]
    data["bankroll"] = amount
    data["last_updated"] = date.today().isoformat()
    data["history"].append({
        "date": date.today().isoformat(),
        "old": old,
        "new": amount,
        "reason": reason,
    })
    _save(data)
    logger.info(f"Bankroll mise à jour : {old:.2f}€ → {amount:.2f}€ ({reason})")


def update_after_bets(bets_played: list[dict]):
    """
    Met à jour la bankroll après les paris du jour.

    bets_played: liste de dicts avec {stake, cote, won}
    """
    data = _load()
    bankroll = data["bankroll"]
    total_profit = 0.0

    for bet in bets_played:
        stake = bet["stake"]
        if bet["won"]:
            profit = stake * bet["cote"] - stake
        else:
            profit = -stake
        total_profit += profit

    new_bankroll = bankroll + total_profit
    data["bankroll"] = round(new_bankroll, 2)
    data["last_updated"] = date.today().isoformat()
    data["history"].append({
        "date": date.today().isoformat(),
        "old": bankroll,
        "new": round(new_bankroll, 2),
        "reason": f"{len(bets_played)} paris, profit {total_profit:+.2f}€",
    })
    _save(data)
    logger.info(f"Bankroll après paris : {bankroll:.2f}€ → {new_bankroll:.2f}€ ({total_profit:+.2f}€)")


def get_stats() -> dict:
    """Retourne les stats de la bankroll."""
    data = _load()
    initial = data.get("initial", 50.0)
    current = data["bankroll"]
    profit = current - initial
    roi = (profit / initial * 100) if initial > 0 else 0
    return {
        "current": current,
        "initial": initial,
        "profit": profit,
        "roi": roi,
        "last_updated": data.get("last_updated", ""),
    }
