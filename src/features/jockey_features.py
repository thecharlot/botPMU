"""
Features jockey et entraîneur.

Calculées à partir de l'historique des courses en base,
avec respect du cutoff temporel.
"""

import logging
from datetime import date, timedelta

from sqlalchemy import and_, func
from sqlalchemy.orm import Session

from src.database.models import Course, Participant, Reunion

logger = logging.getLogger(__name__)


def _get_jockey_stats(
    session: Session,
    jockey: str,
    before_date: date,
    limit: int = 200,
    **filters,
) -> dict:
    """
    Calcule les stats d'un jockey avant une date donnée.

    Args:
        filters: filtres optionnels (discipline, hippodrome_code)

    Returns:
        Dict avec nb_courses, nb_victoires, nb_places, taux_victoire, taux_placement
    """
    query = (
        session.query(Participant)
        .join(Course, Participant.course_id == Course.id)
        .join(Reunion, Course.reunion_id == Reunion.id)
        .filter(
            Participant.jockey == jockey,
            Participant.statut == "PARTANT",
            Participant.ordre_arrivee.isnot(None),
            Reunion.date_reunion < before_date,
        )
    )

    if "discipline" in filters and filters["discipline"]:
        query = query.filter(Course.discipline == filters["discipline"])
    if "hippodrome_code" in filters and filters["hippodrome_code"]:
        query = query.filter(Reunion.hippodrome_code == filters["hippodrome_code"])

    query = query.order_by(Reunion.date_reunion.desc()).limit(limit)
    rows = query.all()

    if not rows:
        return {
            "nb_courses": 0,
            "nb_victoires": 0,
            "nb_places": 0,
            "taux_victoire": 0.0,
            "taux_placement": 0.0,
        }

    nb = len(rows)
    vic = sum(1 for p in rows if p.ordre_arrivee == 1)
    plc = sum(1 for p in rows if p.ordre_arrivee <= 3)

    return {
        "nb_courses": nb,
        "nb_victoires": vic,
        "nb_places": plc,
        "taux_victoire": vic / nb,
        "taux_placement": plc / nb,
    }


def _get_trainer_stats(
    session: Session,
    entraineur: str,
    before_date: date,
    limit: int = 200,
) -> dict:
    """Calcule les stats d'un entraîneur avant une date donnée."""
    rows = (
        session.query(Participant)
        .join(Course, Participant.course_id == Course.id)
        .join(Reunion, Course.reunion_id == Reunion.id)
        .filter(
            Participant.entraineur == entraineur,
            Participant.statut == "PARTANT",
            Participant.ordre_arrivee.isnot(None),
            Reunion.date_reunion < before_date,
        )
        .order_by(Reunion.date_reunion.desc())
        .limit(limit)
        .all()
    )

    if not rows:
        return {
            "nb_courses": 0,
            "nb_victoires": 0,
            "nb_places": 0,
            "taux_victoire": 0.0,
            "taux_placement": 0.0,
        }

    nb = len(rows)
    vic = sum(1 for p in rows if p.ordre_arrivee == 1)
    plc = sum(1 for p in rows if p.ordre_arrivee <= 3)

    return {
        "nb_courses": nb,
        "nb_victoires": vic,
        "nb_places": plc,
        "taux_victoire": vic / nb,
        "taux_placement": plc / nb,
    }


def _get_jockey_trainer_synergy(
    session: Session,
    jockey: str,
    entraineur: str,
    before_date: date,
    limit: int = 100,
) -> dict:
    """Calcule les stats de la combinaison jockey-entraîneur."""
    rows = (
        session.query(Participant)
        .join(Course, Participant.course_id == Course.id)
        .join(Reunion, Course.reunion_id == Reunion.id)
        .filter(
            Participant.jockey == jockey,
            Participant.entraineur == entraineur,
            Participant.statut == "PARTANT",
            Participant.ordre_arrivee.isnot(None),
            Reunion.date_reunion < before_date,
        )
        .order_by(Reunion.date_reunion.desc())
        .limit(limit)
        .all()
    )

    if not rows:
        return {
            "nb_courses": 0,
            "taux_victoire": 0.0,
            "taux_placement": 0.0,
        }

    nb = len(rows)
    vic = sum(1 for p in rows if p.ordre_arrivee == 1)
    plc = sum(1 for p in rows if p.ordre_arrivee <= 3)

    return {
        "nb_courses": nb,
        "taux_victoire": vic / nb,
        "taux_placement": plc / nb,
    }


def compute_jockey_features(
    session: Session,
    participant: Participant,
    course: Course,
    reunion: Reunion,
) -> dict:
    """
    Calcule toutes les features jockey pour un participant.

    Returns:
        Dict de features avec préfixe "j_"
    """
    features = {}
    jockey = participant.jockey
    cutoff = reunion.date_reunion

    if not jockey:
        features["j_nb_courses"] = 0
        features["j_taux_victoire"] = 0.0
        features["j_taux_placement"] = 0.0
        features["j_taux_victoire_recent"] = 0.0
        features["j_taux_victoire_discipline"] = 0.0
        features["j_taux_victoire_hippodrome"] = 0.0
        return features

    # Stats globales (200 dernières courses)
    stats_global = _get_jockey_stats(session, jockey, cutoff, limit=200)
    features["j_nb_courses"] = stats_global["nb_courses"]
    features["j_taux_victoire"] = stats_global["taux_victoire"]
    features["j_taux_placement"] = stats_global["taux_placement"]

    # Stats récentes (30 dernières courses)
    stats_recent = _get_jockey_stats(session, jockey, cutoff, limit=30)
    features["j_taux_victoire_recent"] = stats_recent["taux_victoire"]

    # Stats par discipline
    stats_disc = _get_jockey_stats(
        session, jockey, cutoff, limit=100, discipline=course.discipline
    )
    features["j_taux_victoire_discipline"] = stats_disc["taux_victoire"]

    # Stats par hippodrome
    stats_hippo = _get_jockey_stats(
        session, jockey, cutoff, limit=50, hippodrome_code=reunion.hippodrome_code
    )
    features["j_taux_victoire_hippodrome"] = stats_hippo["taux_victoire"]

    return features


def compute_trainer_features(
    session: Session,
    participant: Participant,
    course: Course,
    reunion: Reunion,
) -> dict:
    """
    Calcule toutes les features entraîneur pour un participant.

    Returns:
        Dict de features avec préfixe "e_"
    """
    features = {}
    entraineur = participant.entraineur
    jockey = participant.jockey
    cutoff = reunion.date_reunion

    if not entraineur:
        features["e_nb_courses"] = 0
        features["e_taux_victoire"] = 0.0
        features["e_taux_placement"] = 0.0
        features["e_taux_victoire_recent"] = 0.0
        features["e_synergie_jockey_victoire"] = 0.0
        features["e_synergie_jockey_placement"] = 0.0
        features["e_synergie_nb_courses"] = 0
        return features

    # Stats globales
    stats_global = _get_trainer_stats(session, entraineur, cutoff, limit=200)
    features["e_nb_courses"] = stats_global["nb_courses"]
    features["e_taux_victoire"] = stats_global["taux_victoire"]
    features["e_taux_placement"] = stats_global["taux_placement"]

    # Stats récentes (50 dernières)
    stats_recent = _get_trainer_stats(session, entraineur, cutoff, limit=50)
    features["e_taux_victoire_recent"] = stats_recent["taux_victoire"]

    # Synergie jockey-entraîneur
    if jockey:
        synergie = _get_jockey_trainer_synergy(session, jockey, entraineur, cutoff)
        features["e_synergie_jockey_victoire"] = synergie["taux_victoire"]
        features["e_synergie_jockey_placement"] = synergie["taux_placement"]
        features["e_synergie_nb_courses"] = synergie["nb_courses"]
    else:
        features["e_synergie_jockey_victoire"] = 0.0
        features["e_synergie_jockey_placement"] = 0.0
        features["e_synergie_nb_courses"] = 0

    return features
