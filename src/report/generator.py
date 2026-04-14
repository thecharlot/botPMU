"""
Générateur de rapport quotidien — format ultra court pour Telegram.
"""

import logging
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from src.bankroll import get_bankroll, get_stats
from src.database.db import get_session, init_db
from src.database.models import Course, Reunion
from src.strategy.kelly import STAKING_METHODS

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = PROJECT_ROOT / "reports"
REPORTS_DIR.mkdir(exist_ok=True)


def _get_race_times(target_date: date) -> dict:
    """Récupère les heures de départ {(reunion, course): 'HHhMM'} depuis la base."""
    times = {}
    try:
        init_db()
        session = get_session()
        courses = (
            session.query(Course)
            .join(Reunion)
            .filter(Reunion.date_reunion == target_date)
            .all()
        )
        for c in courses:
            if c.heure_depart:
                key = (c.reunion.num_officiel, c.num_externe)
                times[key] = c.heure_depart.strftime("%Hh%M")
        session.close()
    except Exception as e:
        logger.debug(f"Impossible de récupérer les heures : {e}")
    return times


def generate_daily_report(
    predictions: pd.DataFrame,
    value_bets: pd.DataFrame,
    target_date: date,
    bankroll: float | None = None,
    staking_method: str = "kelly",
    staking_params: dict | None = None,
) -> str:
    """
    Génère le rapport quotidien — format ultra court.

    Uniquement les paris à jouer + bankroll.
    """
    if staking_params is None:
        staking_params = {}

    if bankroll is None:
        bankroll = get_bankroll()

    staker = STAKING_METHODS.get(staking_method, STAKING_METHODS["fixed"])
    lines = []

    date_str = target_date.strftime("%d/%m/%Y")
    stats = get_stats()

    # ─── En-tête ─────────────────────────────────
    lines.append(f"🏇 Recommandations {date_str}")
    lines.append("")

    if value_bets.empty:
        lines.append("Aucun pari aujourd'hui.")
        lines.append(f"Bankroll : {bankroll:.0f}€")
        return "\n".join(lines)

    # ─── Heures de départ ─────────────────────────
    race_times = _get_race_times(target_date)

    # ─── Paris ───────────────────────────────────
    budget_total = 0.0
    bet_num = 0

    for _, row in value_bets.iterrows():
        bet_num += 1
        cote = row.get("m_cote", 0)
        proba = row.get("pred_proba", 0)
        nom = str(row.get("id_cheval", "?"))
        num = int(row.get("id_num_pmu", 0))
        reunion = int(row.get("id_reunion", 0))
        course = int(row.get("id_course", 0))
        hippo = str(row.get("id_hippodrome", "?"))

        # Type de pari : Placé (le modèle prédit le top 3)
        type_pari = "Placé"
        cote_place = cote / 3.0 if cote > 0 else 0

        # Expected Value (sur cote placé estimée)
        ev = proba * cote_place - 1 if cote_place > 0 else 0

        # Mise
        mise = staker(
            bankroll=bankroll,
            pred_proba=proba,
            cote=cote,
            **staking_params,
        )
        budget_total += mise

        heure = race_times.get((reunion, course), "")
        heure_str = f" ({heure})" if heure else ""
        lines.append(
            f"{bet_num}. R{reunion}C{course} {hippo}{heure_str} — N°{num} {nom}\n"
            f"   {type_pari} | Cote {cote_place:.1f} | EV {ev:+.0%} | Mise {mise:.0f}€"
        )
        lines.append("")

    # ─── Résumé ──────────────────────────────────
    nb_paris = len(value_bets)
    lines.append(f"Budget total : {budget_total:.0f}€ ({nb_paris} paris)")
    lines.append(f"Bankroll : {bankroll:.0f}€ ({stats['profit']:+.0f}€ depuis le début)")

    return "\n".join(lines)


def save_report(report: str, target_date: date) -> Path:
    """Sauvegarde le rapport dans un fichier Markdown."""
    filename = f"rapport_{target_date.strftime('%Y-%m-%d')}.md"
    path = REPORTS_DIR / filename
    with open(path, "w", encoding="utf-8") as f:
        f.write(report)
    logger.info(f"Rapport sauvegardé : {path}")
    return path
