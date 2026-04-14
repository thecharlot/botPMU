"""
Feature Builder — assemble toutes les features pour construire le dataset ML.

Deux modes :
1. build_training_set() : construit le dataset complet pour l'entraînement
   (toutes les courses passées avec résultats)
2. build_prediction_set() : construit les features pour les courses à venir
   (pas de target, pour les prédictions)

Utilise multiprocessing pour paralléliser la construction des features
sur tous les cœurs disponibles.
"""

import logging
import multiprocessing as mp
import os
from datetime import date, datetime
from functools import partial

import pandas as pd
from sqlalchemy.orm import Session

from src.database.db import get_session, init_db
from src.database.models import Course, Participant, Rapport, Reunion
from src.features.horse_features import compute_horse_features
from src.features.jockey_features import compute_jockey_features, compute_trainer_features
from src.features.race_features import compute_market_features, compute_race_features

logger = logging.getLogger(__name__)

# Nombre de workers (1 par cœur, min 1)
NUM_WORKERS = max(1, os.cpu_count() or 1)


def _build_features_for_course(
    session: Session,
    course: Course,
    reunion: Reunion,
) -> list[dict]:
    """
    Calcule les features de tous les participants d'une course.

    Returns:
        Liste de dicts (un par participant), chacun contenant :
        - identifiants (date, reunion, course, cheval, jockey…)
        - toutes les features (h_, j_, e_, r_, m_)
        - targets (position à l'arrivée)
    """
    participants = (
        session.query(Participant)
        .filter(
            Participant.course_id == course.id,
            Participant.statut == "PARTANT",
        )
        .all()
    )

    if not participants:
        return []

    rows = []
    for p in participants:
        row = {}

        # --- Identifiants (non utilisés comme features, mais utiles pour l'analyse) ---
        row["id_date"] = reunion.date_reunion
        row["id_reunion"] = reunion.num_officiel
        row["id_course"] = course.num_externe
        row["id_hippodrome"] = reunion.hippodrome_code
        row["id_cheval"] = p.nom
        row["id_num_pmu"] = p.num_pmu
        row["id_jockey"] = p.jockey
        row["id_entraineur"] = p.entraineur
        row["id_course_id"] = course.id
        row["id_participant_id"] = p.id

        # --- Features cheval ---
        row.update(compute_horse_features(session, p, course, reunion))

        # --- Features jockey ---
        row.update(compute_jockey_features(session, p, course, reunion))

        # --- Features entraîneur ---
        row.update(compute_trainer_features(session, p, course, reunion))

        # --- Features course ---
        row.update(compute_race_features(p, course, reunion))

        # --- Features marché ---
        row.update(compute_market_features(p, participants))

        # --- Targets ---
        if p.ordre_arrivee is not None:
            row["target_win"] = 1 if p.ordre_arrivee == 1 else 0
            row["target_place"] = 1 if p.ordre_arrivee <= 3 else 0
            row["target_position"] = p.ordre_arrivee
        else:
            row["target_win"] = None
            row["target_place"] = None
            row["target_position"] = None

        # --- Rapport placé réel (pour backtest, pas une feature) ---
        # Priorité au pool INTERNET (PMU.fr), fallback sur PDV (historique)
        rapport_place = session.query(Rapport).filter(
            Rapport.course_id == course.id,
            Rapport.type_pari == "E_SIMPLE_PLACE",
            Rapport.combinaison.like(f"{p.num_pmu}|%"),
        ).first()
        if not rapport_place:
            rapport_place = session.query(Rapport).filter(
                Rapport.course_id == course.id,
                Rapport.type_pari == "SIMPLE_PLACE",
                Rapport.combinaison.like(f"{p.num_pmu}|%"),
            ).first()
        row["rapport_place"] = rapport_place.rapport if rapport_place and rapport_place.rapport else 0.0

        rows.append(row)

    return rows


def _worker_process_chunk(course_ids: list[int]) -> list[dict]:
    """
    Worker multiprocessing : traite un batch de courses.

    Chaque worker crée sa propre session SQLite (lectures concurrentes OK).
    """
    from src.database.db import reset_engine, get_session, init_db

    # Chaque worker doit créer son propre engine (le singleton du parent n'est pas safe)
    reset_engine()
    init_db()
    session = get_session()
    all_rows = []

    try:
        for course_id in course_ids:
            course = session.query(Course).get(course_id)
            if course is None:
                continue
            reunion = session.query(Reunion).get(course.reunion_id)
            if reunion is None:
                continue

            rows = _build_features_for_course(session, course, reunion)
            all_rows.extend(rows)
    finally:
        session.close()

    return all_rows


def build_training_set(
    start_date: date | None = None,
    end_date: date | None = None,
    min_history_days: int = 90,
    disciplines: list[str] | None = None,
) -> pd.DataFrame:
    """
    Construit le dataset d'entraînement complet.

    Utilise multiprocessing pour paralléliser sur tous les cœurs.

    Args:
        start_date: début de la période (défaut: début des données)
        end_date: fin de la période (défaut: fin des données)
        min_history_days: nombre minimum de jours d'historique avant de
                         commencer à générer des features (évite le cold start)
        disciplines: filtre sur les disciplines (None = toutes)

    Returns:
        DataFrame avec toutes les features et targets
    """
    init_db()
    session = get_session()

    try:
        # Récupérer toutes les courses avec résultats
        query = (
            session.query(Course.id)
            .join(Reunion, Course.reunion_id == Reunion.id)
            .filter(Course.is_arrivee_definitive == True)
        )

        if start_date:
            query = query.filter(Reunion.date_reunion >= start_date)
        if end_date:
            query = query.filter(Reunion.date_reunion <= end_date)
        if disciplines:
            query = query.filter(Course.discipline.in_(disciplines))

        query = query.order_by(Reunion.date_reunion, Course.num_externe)
        course_ids = [row[0] for row in query.all()]
    finally:
        session.close()

    total = len(course_ids)
    logger.info(f"Construction du dataset : {total} courses à traiter ({NUM_WORKERS} workers)")

    if total == 0:
        return pd.DataFrame()

    # Découper en petits chunks (500 courses max) pour limiter la taille
    # des données renvoyées par chaque worker via le pipe multiprocessing
    chunk_size = min(500, max(1, total // NUM_WORKERS))
    chunks = [
        course_ids[i:i + chunk_size]
        for i in range(0, total, chunk_size)
    ]

    # Lancer les workers — convertir chaque chunk en DataFrame immédiatement
    # pour économiser la mémoire (pas de liste de 658K dicts en RAM)
    partial_dfs = []
    total_rows = 0
    with mp.Pool(processes=NUM_WORKERS) as pool:
        results = pool.imap_unordered(_worker_process_chunk, chunks)
        done = 0
        for chunk_rows in results:
            if chunk_rows:
                partial_dfs.append(pd.DataFrame(chunk_rows))
                total_rows += len(chunk_rows)
            done += 1
            logger.info(
                f"  Worker {done}/{len(chunks)} terminé — "
                f"{total_rows} lignes au total"
            )

    logger.info(f"Dataset terminé : {total_rows} lignes, {total} courses")

    if not partial_dfs:
        return pd.DataFrame()

    df = pd.concat(partial_dfs, ignore_index=True)
    del partial_dfs  # Libérer la mémoire des DataFrames partiels

    # Trier par date pour cohérence
    if "id_date" in df.columns:
        df = df.sort_values(["id_date", "id_reunion", "id_course", "id_num_pmu"])
        df = df.reset_index(drop=True)
    return df


def build_prediction_set(
    target_date: date,
    disciplines: list[str] | None = None,
) -> pd.DataFrame:
    """
    Construit les features pour les courses d'une date donnée (prédiction).

    Args:
        target_date: date des courses à prédire
        disciplines: filtre sur les disciplines (None = toutes)

    Returns:
        DataFrame avec les features (sans targets)
    """
    init_db()
    session = get_session()

    try:
        query = (
            session.query(Course, Reunion)
            .join(Reunion, Course.reunion_id == Reunion.id)
            .filter(Reunion.date_reunion == target_date)
        )

        if disciplines:
            query = query.filter(Course.discipline.in_(disciplines))

        query = query.order_by(Course.num_externe)
        courses = query.all()

        logger.info(f"Prédiction pour le {target_date} : {len(courses)} courses")

        all_rows = []
        for course, reunion in courses:
            rows = _build_features_for_course(session, course, reunion)
            all_rows.extend(rows)

        if not all_rows:
            return pd.DataFrame()

        df = pd.DataFrame(all_rows)
        return df

    finally:
        session.close()


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Retourne la liste des colonnes de features (exclut identifiants et targets)."""
    return [
        col for col in df.columns
        if col.startswith(("h_", "j_", "e_", "r_", "m_"))
    ]


def get_id_columns(df: pd.DataFrame) -> list[str]:
    """Retourne la liste des colonnes d'identifiants."""
    return [col for col in df.columns if col.startswith("id_")]


def get_target_columns(df: pd.DataFrame) -> list[str]:
    """Retourne la liste des colonnes de targets."""
    return [col for col in df.columns if col.startswith("target_")]
