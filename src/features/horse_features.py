"""
Features cheval — calculées à partir de l'historique des courses.

Toutes les fonctions respectent le cutoff temporel :
on ne regarde que les courses AVANT la date de la course cible.
"""

import logging
from datetime import date, timedelta

from sqlalchemy import and_
from sqlalchemy.orm import Session

from src.database.models import Course, Participant, Reunion
from src.features.music_decoder import music_positions, music_stats

logger = logging.getLogger(__name__)


def _get_horse_history(
    session: Session,
    nom_cheval: str,
    before_date: date,
    limit: int = 50,
) -> list[dict]:
    """
    Récupère l'historique des courses d'un cheval avant une date donnée.

    Retourne une liste de dicts avec les infos de chaque participation,
    ordonnée de la plus récente à la plus ancienne.
    """
    rows = (
        session.query(Participant, Course, Reunion)
        .join(Course, Participant.course_id == Course.id)
        .join(Reunion, Course.reunion_id == Reunion.id)
        .filter(
            Participant.nom == nom_cheval,
            Participant.statut == "PARTANT",
            Participant.ordre_arrivee.isnot(None),
            Reunion.date_reunion < before_date,
        )
        .order_by(Reunion.date_reunion.desc())
        .limit(limit)
        .all()
    )

    history = []
    for participant, course, reunion in rows:
        history.append({
            "date": reunion.date_reunion,
            "position": participant.ordre_arrivee,
            "nb_partants": course.nombre_partants or 1,
            "distance": course.distance,
            "discipline": course.discipline,
            "hippodrome": reunion.hippodrome_code,
            "terrain": course.etat_terrain,
            "cote": participant.cote_direct,
            "gains_carriere": participant.gains_carriere,
            "jockey": participant.jockey,
            "entraineur": participant.entraineur,
        })

    return history


def compute_horse_features(
    session: Session,
    participant: Participant,
    course: Course,
    reunion: Reunion,
) -> dict:
    """
    Calcule toutes les features pour un cheval dans une course.

    Args:
        session: session DB
        participant: le participant (cheval) pour lequel calculer
        course: la course cible
        reunion: la réunion de la course

    Returns:
        Dict de features avec préfixe "h_"
    """
    features = {}
    cutoff = reunion.date_reunion
    nom = participant.nom

    # --- Features depuis la musique (toujours disponibles, même sans historique en base) ---
    ms = music_stats(participant.musique)
    ms5 = music_stats(participant.musique, n=5)
    ms10 = music_stats(participant.musique, n=10)

    features["h_music_nb_courses"] = ms["nb_courses"]
    features["h_music_victoires"] = ms["nb_victoires"]
    features["h_music_taux_victoire"] = ms["taux_victoire"]
    features["h_music_taux_placement"] = ms["taux_placement"]
    features["h_music_pos_moyenne"] = ms["position_moyenne"]
    features["h_music_derniere_pos"] = ms["derniere_position"]
    features["h_music_tendance"] = ms["tendance"]

    features["h_music5_taux_victoire"] = ms5["taux_victoire"]
    features["h_music5_taux_placement"] = ms5["taux_placement"]
    features["h_music5_pos_moyenne"] = ms5["position_moyenne"]

    features["h_music10_taux_victoire"] = ms10["taux_victoire"]
    features["h_music10_taux_placement"] = ms10["taux_placement"]
    features["h_music10_pos_moyenne"] = ms10["position_moyenne"]

    # --- Features depuis l'historique en base ---
    history = _get_horse_history(session, nom, cutoff)

    if not history:
        # Cheval sans historique en base — valeurs par défaut
        features["h_nb_courses_hist"] = 0
        features["h_taux_victoire_5"] = 0.0
        features["h_taux_victoire_10"] = 0.0
        features["h_taux_victoire_20"] = 0.0
        features["h_taux_placement_5"] = 0.0
        features["h_taux_placement_10"] = 0.0
        features["h_taux_placement_20"] = 0.0
        features["h_gains_moyens"] = 0.0
        features["h_jours_depuis_derniere"] = -1
        features["h_perf_discipline"] = 0.0
        features["h_perf_distance"] = 0.0
        features["h_perf_terrain"] = 0.0
        features["h_perf_hippodrome"] = 0.0
        features["h_tendance_forme"] = 0.0
        features["h_regularite"] = 0.0
        return features

    features["h_nb_courses_hist"] = len(history)

    # --- Taux victoire / placement sur N dernières ---
    for n in (5, 10, 20):
        subset = history[:n]
        if subset:
            nb = len(subset)
            vic = sum(1 for h in subset if h["position"] == 1)
            plc = sum(1 for h in subset if h["position"] <= 3)
            features[f"h_taux_victoire_{n}"] = vic / nb
            features[f"h_taux_placement_{n}"] = plc / nb
        else:
            features[f"h_taux_victoire_{n}"] = 0.0
            features[f"h_taux_placement_{n}"] = 0.0

    # --- Gains moyens par course ---
    gains = participant.gains_carriere or 0
    nb_total = participant.nombre_courses or 1
    features["h_gains_moyens"] = gains / max(nb_total, 1)

    # --- Fraîcheur : jours depuis la dernière course ---
    last_date = history[0]["date"]
    features["h_jours_depuis_derniere"] = (cutoff - last_date).days

    # --- Performance par discipline ---
    disc_target = course.discipline
    disc_courses = [h for h in history if h["discipline"] == disc_target]
    if disc_courses:
        features["h_perf_discipline"] = sum(
            1 for h in disc_courses if h["position"] <= 3
        ) / len(disc_courses)
    else:
        features["h_perf_discipline"] = 0.0

    # --- Performance par distance (±200m) ---
    dist_target = course.distance or 0
    dist_courses = [
        h for h in history
        if h["distance"] and abs((h["distance"] or 0) - dist_target) <= 200
    ]
    if dist_courses:
        features["h_perf_distance"] = sum(
            1 for h in dist_courses if h["position"] <= 3
        ) / len(dist_courses)
    else:
        features["h_perf_distance"] = 0.0

    # --- Performance par terrain ---
    terrain_target = course.etat_terrain
    if terrain_target:
        terrain_courses = [h for h in history if h["terrain"] == terrain_target]
        if terrain_courses:
            features["h_perf_terrain"] = sum(
                1 for h in terrain_courses if h["position"] <= 3
            ) / len(terrain_courses)
        else:
            features["h_perf_terrain"] = 0.0
    else:
        features["h_perf_terrain"] = 0.0

    # --- Performance par hippodrome ---
    hippo_target = reunion.hippodrome_code
    if hippo_target:
        hippo_courses = [h for h in history if h["hippodrome"] == hippo_target]
        if hippo_courses:
            features["h_perf_hippodrome"] = sum(
                1 for h in hippo_courses if h["position"] <= 3
            ) / len(hippo_courses)
        else:
            features["h_perf_hippodrome"] = 0.0
    else:
        features["h_perf_hippodrome"] = 0.0

    # --- Tendance de forme (3 dernières vs 3 précédentes) ---
    if len(history) >= 6:
        recent = sum(h["position"] for h in history[:3]) / 3
        ancien = sum(h["position"] for h in history[3:6]) / 3
        features["h_tendance_forme"] = ancien - recent  # positif = amélioration
    else:
        features["h_tendance_forme"] = 0.0

    # --- Régularité (écart-type des positions) ---
    positions = [h["position"] for h in history[:10]]
    if len(positions) >= 2:
        moy = sum(positions) / len(positions)
        variance = sum((p - moy) ** 2 for p in positions) / len(positions)
        features["h_regularite"] = variance ** 0.5
    else:
        features["h_regularite"] = 0.0

    return features
