"""
Re-scrape les rapports INTERNET (pool e-paris / PMU.fr) pour toutes les courses
existantes en BDD. Ajoute les rapports E_SIMPLE_PLACE etc. sans toucher aux anciens
rapports PDV (SIMPLE_PLACE).

Usage:
    python scripts/rescrape_internet_rapports.py [--start 2023-01-01] [--end 2026-03-12]
"""

import argparse
import logging
import sys
import time
from datetime import date, timedelta

sys.path.insert(0, ".")

from src.collector.pmu_api import PMUClient
from src.collector.scraper import _parse_rapports
from src.database.db import get_session
from src.database.models import Course, Rapport, Reunion

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)


def rescrape_day(client: PMUClient, session, d: date) -> int:
    """Re-scrape les rapports INTERNET pour une journée. Retourne le nb de courses mises à jour."""
    reunions = session.query(Reunion).filter_by(date_reunion=d).all()
    if not reunions:
        return 0

    updated = 0
    for reunion in reunions:
        courses = session.query(Course).filter_by(reunion_id=reunion.id).all()
        for course in courses:
            # Vérifier si on a déjà les rapports INTERNET pour cette course
            with session.no_autoflush:
                has_internet = (
                    session.query(Rapport)
                    .filter(
                        Rapport.course_id == course.id,
                        Rapport.type_pari.like("E_%"),
                    )
                    .count()
                )
            if has_internet > 0:
                continue

            try:
                rapports_data = client.get_rapports_definitifs(
                    d, reunion.num_officiel, course.num_externe
                )
            except Exception as e:
                logger.warning(f"Erreur API {d} R{reunion.num_officiel}C{course.num_externe}: {e}")
                continue

            if rapports_data:
                rapports = _parse_rapports(rapports_data, course)
                # Ne garder que les rapports E_* (INTERNET)
                internet_rapports = [r for r in rapports if r.type_pari.startswith("E_")]
                if internet_rapports:
                    for r in internet_rapports:
                        # Détacher du relationship pour éviter les autoflush
                        r.course_id = course.id
                        r.course = None
                    session.bulk_save_objects(internet_rapports)
                    updated += 1

    # Commit avec retry en cas de database locked
    for attempt in range(5):
        try:
            session.commit()
            break
        except Exception as e:
            if "locked" in str(e).lower() and attempt < 4:
                session.rollback()
                logger.warning(f"DB locked pour {d}, retry {attempt + 1}/5...")
                time.sleep(2)
            else:
                session.rollback()
                logger.error(f"Erreur commit {d}: {e}")
                break

    return updated


def main():
    parser = argparse.ArgumentParser(description="Re-scrape rapports INTERNET")
    parser.add_argument("--start", type=str, default="2023-01-01")
    parser.add_argument("--end", type=str, default=str(date.today()))
    args = parser.parse_args()

    start = date.fromisoformat(args.start)
    end = date.fromisoformat(args.end)
    total_days = (end - start).days + 1

    logger.info(f"Re-scraping rapports INTERNET du {start} au {end} ({total_days} jours)")

    client = PMUClient()
    session = get_session()

    total_updated = 0
    d = start
    day_count = 0

    while d <= end:
        day_count += 1
        updated = rescrape_day(client, session, d)
        total_updated += updated

        if day_count % 30 == 0 or updated > 0:
            logger.info(
                f"[{day_count}/{total_days}] {d} — {updated} courses MAJ "
                f"(total: {total_updated})"
            )

        d += timedelta(days=1)

    session.close()
    logger.info(f"Terminé ! {total_updated} courses mises à jour sur {total_days} jours.")


if __name__ == "__main__":
    main()
