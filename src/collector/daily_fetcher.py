"""
Fetcher quotidien — récupère le programme du lendemain.

Destiné à être appelé chaque soir (via cron / scheduler)
pour alimenter le pipeline de prédiction.
"""

import logging
from datetime import date, timedelta

from src.collector.pmu_api import PMUClient
from src.collector.scraper import scrape_day
from src.database.db import get_session, init_db

logger = logging.getLogger(__name__)


def fetch_tomorrow(client: PMUClient | None = None) -> dict:
    """
    Récupère et stocke le programme de demain.

    Retourne les stats de scraping.
    """
    if client is None:
        client = PMUClient()

    init_db()
    session = get_session()

    tomorrow = date.today() + timedelta(days=1)
    logger.info(f"Récupération du programme du {tomorrow}…")

    try:
        stats = scrape_day(client, session, tomorrow)
        logger.info(
            f"Programme du {tomorrow} : {stats['reunions']} réunions, "
            f"{stats['courses']} courses, {stats['participants']} participants"
        )
        return stats
    finally:
        session.close()


def fetch_today(client: PMUClient | None = None) -> dict:
    """
    Récupère et stocke le programme d'aujourd'hui.
    Utile pour mettre à jour les cotes et résultats en cours de journée.
    """
    if client is None:
        client = PMUClient()

    init_db()
    session = get_session()

    today = date.today()
    logger.info(f"Récupération du programme du {today}…")

    try:
        stats = scrape_day(client, session, today)
        return stats
    finally:
        session.close()


def update_results(d: date | None = None, client: PMUClient | None = None):
    """
    Met à jour les résultats et rapports définitifs pour une date donnée.
    Par défaut, met à jour les résultats d'aujourd'hui.
    """
    if d is None:
        d = date.today()
    if client is None:
        client = PMUClient()

    init_db()
    session = get_session()

    from src.database.models import Course, Reunion, Rapport
    from src.collector.scraper import _parse_rapports

    logger.info(f"Mise à jour des résultats du {d}…")

    try:
        reunions = session.query(Reunion).filter_by(date_reunion=d).all()
        updated = 0

        for reunion in reunions:
            courses = session.query(Course).filter_by(reunion_id=reunion.id).all()
            for course in courses:
                # Vérifier si on a déjà les rapports
                existing_rapports = session.query(Rapport).filter_by(course_id=course.id).count()
                if existing_rapports > 0:
                    continue

                # Récupérer les résultats depuis l'API
                rapports_data = client.get_rapports_definitifs(
                    d, reunion.num_officiel, course.num_externe
                )
                if rapports_data:
                    rapports = _parse_rapports(rapports_data, course)
                    session.add_all(rapports)
                    updated += 1

                    # Mettre à jour le statut de la course
                    course_detail = client.get_course(d, reunion.num_officiel, course.num_externe)
                    if course_detail:
                        ordre_arr = course_detail.get("ordreArrivee", [])
                        if isinstance(ordre_arr, list) and ordre_arr:
                            if isinstance(ordre_arr[0], list):
                                course.ordre_arrivee = "-".join(str(n) for n in ordre_arr[0])
                            else:
                                course.ordre_arrivee = "-".join(str(n) for n in ordre_arr)
                        course.is_arrivee_definitive = course_detail.get(
                            "isArriveeDefinitive", False
                        )

        session.commit()
        logger.info(f"  → {updated} courses mises à jour avec rapports définitifs")
        return updated

    finally:
        session.close()
