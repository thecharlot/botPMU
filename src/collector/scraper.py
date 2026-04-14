"""
Scraper historique PMU.

Itère jour par jour sur une plage de dates, collecte le programme,
les participants et les rapports de chaque course, et stocke tout en base.
"""

import logging
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import yaml
from sqlalchemy.orm import Session

from src.collector.pmu_api import PMUClient
from src.database.db import get_session, init_db
from src.database.models import (
    Course,
    Participant,
    Rapport,
    Reunion,
    ScrapingLog,
)

logger = logging.getLogger(__name__)


def _load_scraper_config() -> dict:
    config_path = Path(__file__).resolve().parents[2] / "config" / "settings.yaml"
    default = {
        "start_date": "2023-01-01",
        "end_date": None,
        "batch_size": 7,
        "batch_pause_seconds": 5,
    }
    if config_path.exists():
        with open(config_path) as f:
            cfg = yaml.safe_load(f)
        return {**default, **cfg.get("scraper", {})}
    return default


# ──────────────────────────────────────────────
# Parsing des données API → modèles DB
# ──────────────────────────────────────────────

def _parse_reunion(reunion_data: dict, date_reunion: date) -> Reunion:
    """Convertit les données JSON d'une réunion en objet Reunion."""
    hippodrome = reunion_data.get("hippodrome", {})
    pays = reunion_data.get("pays", {})
    return Reunion(
        date_reunion=date_reunion,
        num_officiel=reunion_data.get("numOfficiel"),
        num_externe=reunion_data.get("numExterne"),
        nature=reunion_data.get("nature"),
        hippodrome_code=hippodrome.get("code"),
        hippodrome_nom=hippodrome.get("libelleCourt") or hippodrome.get("libelleLong"),
        pays_code=pays.get("code"),
    )


def _parse_course(course_data: dict, reunion: Reunion) -> Course:
    """Convertit les données JSON d'une course en objet Course."""
    penetrometre = course_data.get("penetrometre") or {}

    # Valeur du pénétromètre — l'API peut renvoyer "3,0" (virgule française)
    penetro_val = penetrometre.get("valeurMesure")
    if isinstance(penetro_val, str):
        penetro_val = penetro_val.replace(",", ".")
        try:
            penetro_val = float(penetro_val)
        except ValueError:
            penetro_val = None
    elif penetro_val is not None:
        try:
            penetro_val = float(penetro_val)
        except (ValueError, TypeError):
            penetro_val = None

    # Ordre d'arrivée sous forme de string "3-7-1-12-5"
    ordre_arr_raw = course_data.get("ordreArrivee", [])
    if isinstance(ordre_arr_raw, list) and ordre_arr_raw:
        # L'API retourne parfois une liste de listes
        if isinstance(ordre_arr_raw[0], list):
            ordre_str = "-".join(str(n) for n in ordre_arr_raw[0])
        else:
            ordre_str = "-".join(str(n) for n in ordre_arr_raw)
    else:
        ordre_str = None

    # Heure de départ (timestamp ms → datetime)
    heure_ts = course_data.get("heureDepart")
    heure_depart = datetime.fromtimestamp(heure_ts / 1000) if heure_ts else None

    return Course(
        reunion=reunion,
        num_ordre=course_data.get("numOrdre"),
        num_externe=course_data.get("numExterne"),
        libelle=course_data.get("libelle") or course_data.get("libelleCourt"),
        heure_depart=heure_depart,
        distance=course_data.get("distance"),
        discipline=course_data.get("discipline"),
        specialite=course_data.get("specialite"),
        type_piste=course_data.get("typePiste"),
        corde=course_data.get("corde"),
        etat_terrain=penetrometre.get("libelle") or penetrometre.get("intitule"),
        penetrometre_valeur=penetro_val,
        condition_age=course_data.get("conditionAge"),
        condition_sexe=course_data.get("conditionSexe"),
        nombre_partants=course_data.get("nombreDeclaresPartants"),
        montant_prix=course_data.get("montantPrix"),
        montant_1er=course_data.get("montantOffert1er"),
        statut=course_data.get("statut"),
        ordre_arrivee=ordre_str,
        is_arrivee_definitive=course_data.get("isArriveeDefinitive", False),
    )


def _parse_participant(p: dict, course: Course) -> Participant:
    """Convertit les données JSON d'un participant en objet Participant."""
    gains = p.get("gainsParticipant", {})

    # Cotes
    rapport_ref = p.get("dernierRapportReference", {})
    rapport_direct = p.get("dernierRapportDirect", {})

    # Poids : l'API fournit en hectogrammes → on convertit en kg
    poids_raw = p.get("handicapPoids")
    poids_kg = poids_raw / 10.0 if poids_raw else None

    # Distance avec le précédent
    dist_prev = p.get("distanceChevalPrecedent", {})
    dist_prev_str = dist_prev.get("libelleCourt") if isinstance(dist_prev, dict) else None

    return Participant(
        course=course,
        num_pmu=p.get("numPmu"),
        nom=p.get("nom", "INCONNU"),
        age=p.get("age"),
        sexe=p.get("sexe"),
        race=p.get("race"),
        pays=p.get("pays"),
        robe=(p.get("robe", {}) or {}).get("libelleCourt"),
        nom_pere=p.get("nomPere"),
        nom_mere=p.get("nomMere"),
        nom_pere_mere=p.get("nomPereMere"),
        jockey=p.get("driver"),
        entraineur=p.get("entraineur"),
        proprietaire=p.get("proprietaire"),
        statut=p.get("statut"),
        place_corde=p.get("placeCorde"),
        handicap_poids=poids_kg,
        handicap_valeur=p.get("handicapValeur"),
        oeilleres=p.get("oeilleres"),
        musique=p.get("musique"),
        nombre_courses=p.get("nombreCourses"),
        nombre_victoires=p.get("nombreVictoires"),
        nombre_places=p.get("nombrePlaces"),
        nombre_places_second=p.get("nombrePlacesSecond"),
        nombre_places_troisieme=p.get("nombrePlacesTroisieme"),
        gains_carriere=(gains.get("gainsCarriere") or 0) / 100.0,
        gains_victoires=(gains.get("gainsVictoires") or 0) / 100.0,
        gains_place=(gains.get("gainsPlace") or 0) / 100.0,
        gains_annee_en_cours=(gains.get("gainsAnneeEnCours") or 0) / 100.0,
        gains_annee_precedente=(gains.get("gainsAnneePrecedente") or 0) / 100.0,
        cote_probable=rapport_ref.get("rapport") if isinstance(rapport_ref, dict) else None,
        cote_direct=rapport_direct.get("rapport") if isinstance(rapport_direct, dict) else None,
        est_favori=(rapport_direct.get("favoris", False) if isinstance(rapport_direct, dict) else False),
        ordre_arrivee=p.get("ordreArrivee"),
        distance_precedent=dist_prev_str,
        est_inedit=p.get("indicateurInedit", False),
        jument_pleine=p.get("jumentPleine", False),
    )


def _parse_rapports(rapports_data, course: Course) -> list[Rapport]:
    """
    Parse les rapports définitifs.
    L'API retourne une liste de dicts, chacun avec un typePari et une liste de rapports.

    Structure :
    [
      {
        "typePari": "SIMPLE_GAGNANT",
        "rapports": [
          {"combinaison": "9", "dividendePourUnEuro": 1130, ...}
        ]
      },
      ...
    ]
    Les montants sont en centimes d'euros.
    """
    rapports = []
    if not rapports_data:
        return rapports

    # L'API retourne une liste d'objets par type de pari
    if not isinstance(rapports_data, list):
        return rapports

    for pari_bloc in rapports_data:
        if not isinstance(pari_bloc, dict):
            continue
        type_pari = pari_bloc.get("typePari")
        if not type_pari:
            continue

        for combo in pari_bloc.get("rapports", []):
            if not isinstance(combo, dict):
                continue
            comb_str = combo.get("combinaison")
            if not comb_str:
                continue

            # dividendePourUnEuro est en centimes → convertir en euros
            rapport_centimes = combo.get("dividendePourUnEuro")
            if rapport_centimes:
                rapport_val = rapport_centimes / 100.0
            else:
                rapport_val = None

            # Ajouter le libellé pour différencier les variantes
            # (ex: Multi en 4 vs Multi en 5, Ordre vs Désordre, Bonus…)
            libelle = combo.get("libelle", "")
            if libelle:
                comb_key = f"{comb_str}|{libelle}"
            else:
                comb_key = comb_str

            if comb_str and rapport_val:
                rapports.append(Rapport(
                    course=course,
                    type_pari=type_pari,
                    combinaison=comb_key,
                    rapport=rapport_val,
                ))
    return rapports


# ──────────────────────────────────────────────
# Scraping d'une journée complète
# ──────────────────────────────────────────────

def scrape_day(client: PMUClient, session: Session, d: date) -> dict:
    """
    Scrape toutes les courses d'une journée et stocke en base.

    Retourne un dict de stats :
      {"reunions": int, "courses": int, "participants": int, "status": str}
    """
    stats = {"reunions": 0, "courses": 0, "participants": 0, "status": "OK"}

    # Vérifier si déjà scrapé
    existing = session.query(ScrapingLog).filter_by(date_scraped=d, status="OK").first()
    if existing:
        logger.info(f"{d} déjà scrapé — skip")
        stats["status"] = "ALREADY_DONE"
        return stats

    logger.info(f"Scraping du {d}…")
    reunions_data = client.get_reunions(d)

    if not reunions_data:
        logger.info(f"Pas de réunions le {d}")
        session.add(ScrapingLog(date_scraped=d, status="NO_RACES"))
        session.commit()
        stats["status"] = "NO_RACES"
        return stats

    for reunion_data in reunions_data:
        reunion = _parse_reunion(reunion_data, d)
        session.add(reunion)
        stats["reunions"] += 1

        courses_data = client.get_courses_for_reunion(reunion_data)
        for course_data in courses_data:
            course = _parse_course(course_data, reunion)
            session.add(course)
            stats["courses"] += 1

            # Récupérer les participants détaillés
            num_r = reunion_data.get("numOfficiel")
            num_c = course_data.get("numExterne")

            participants_data = client.get_participants(d, num_r, num_c)
            if participants_data:
                for p_data in participants_data:
                    participant = _parse_participant(p_data, course)
                    session.add(participant)
                    stats["participants"] += 1

            # Récupérer les rapports définitifs (seulement si course terminée)
            if course_data.get("isArriveeDefinitive"):
                rapports_data = client.get_rapports_definitifs(d, num_r, num_c)
                if rapports_data:
                    rapports = _parse_rapports(rapports_data, course)
                    session.add_all(rapports)

    # Log de scraping
    session.add(ScrapingLog(
        date_scraped=d,
        nb_reunions=stats["reunions"],
        nb_courses=stats["courses"],
        nb_participants=stats["participants"],
        status="OK",
    ))
    session.commit()
    logger.info(
        f"  → {stats['reunions']} réunions, {stats['courses']} courses, "
        f"{stats['participants']} participants"
    )
    return stats


# ──────────────────────────────────────────────
# Scraping historique sur une plage de dates
# ──────────────────────────────────────────────

def scrape_history(
    start: date | None = None,
    end: date | None = None,
    client: PMUClient | None = None,
):
    """
    Lance le scraping historique jour par jour.

    Args:
        start: date de début (défaut: config)
        end: date de fin (défaut: hier)
        client: instance PMUClient (optionnel)
    """
    config = _load_scraper_config()

    if start is None:
        start = datetime.strptime(config["start_date"], "%Y-%m-%d").date()
    if end is None:
        end_str = config.get("end_date")
        if end_str:
            end = datetime.strptime(end_str, "%Y-%m-%d").date()
        else:
            end = date.today() - timedelta(days=1)

    batch_size = config["batch_size"]
    batch_pause = config["batch_pause_seconds"]

    if client is None:
        client = PMUClient()

    init_db()
    session = get_session()

    logger.info(f"=== Scraping historique du {start} au {end} ===")
    total_stats = {"reunions": 0, "courses": 0, "participants": 0, "days": 0, "errors": 0}
    current = start
    batch_count = 0

    try:
        while current <= end:
            try:
                day_stats = scrape_day(client, session, current)
                if day_stats["status"] not in ("ALREADY_DONE",):
                    total_stats["reunions"] += day_stats["reunions"]
                    total_stats["courses"] += day_stats["courses"]
                    total_stats["participants"] += day_stats["participants"]
                    total_stats["days"] += 1
            except Exception as e:
                logger.error(f"Erreur pour le {current}: {e}")
                total_stats["errors"] += 1
                # Enregistrer l'erreur
                session.rollback()
                session.add(ScrapingLog(
                    date_scraped=current,
                    status="ERROR",
                    error_message=str(e)[:500],
                ))
                session.commit()

            current += timedelta(days=1)
            batch_count += 1

            # Pause entre les batchs
            if batch_count >= batch_size:
                logger.info(f"Pause de {batch_pause}s entre les batchs…")
                time.sleep(batch_pause)
                batch_count = 0

    finally:
        session.close()

    logger.info(
        f"=== Scraping terminé : {total_stats['days']} jours, "
        f"{total_stats['reunions']} réunions, {total_stats['courses']} courses, "
        f"{total_stats['participants']} participants, {total_stats['errors']} erreurs ==="
    )
    return total_stats
