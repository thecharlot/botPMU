"""
Features course et features marché (cotes).
"""

import logging

from src.database.models import Course, Participant, Reunion

logger = logging.getLogger(__name__)

# Mapping des disciplines pour encodage numérique
DISCIPLINE_ENCODING = {
    "PLAT": 0,
    "ATTELE": 1,
    "MONTE": 2,
    "STEEPLECHASE": 3,
    "HAIE": 4,
    "CROSS": 5,
}

# Catégories de distance
def _distance_category(distance: int | None) -> int:
    """Catégorise la distance : 0=court, 1=moyen, 2=long, 3=très long."""
    if not distance:
        return 1  # moyen par défaut
    if distance < 1400:
        return 0
    elif distance < 2000:
        return 1
    elif distance < 2800:
        return 2
    else:
        return 3


# Catégories de terrain
TERRAIN_ENCODING = {
    "BON": 0, "Bon": 0,
    "ASSEZ BON": 1,
    "SOUPLE": 2, "Souple": 2,
    "TRES SOUPLE": 3,
    "COLLANT": 4, "Collant": 4,
    "LOURD": 5, "Lourd": 5,
    "TRES LOURD": 6,
    "PSF": 7, "PSF STANDARD": 7, "PSF RAPIDE": 7,
    "SEC": 0,
}


def compute_race_features(
    participant: Participant,
    course: Course,
    reunion: Reunion,
) -> dict:
    """
    Calcule les features liées à la course elle-même.

    Returns:
        Dict de features avec préfixe "r_"
    """
    features = {}

    # Nombre de partants
    features["r_nb_partants"] = course.nombre_partants or 0

    # Distance
    features["r_distance"] = course.distance or 0
    features["r_distance_cat"] = _distance_category(course.distance)

    # Discipline (encodée numériquement)
    features["r_discipline"] = DISCIPLINE_ENCODING.get(course.discipline, -1)

    # Terrain
    terrain = course.etat_terrain or ""
    features["r_terrain"] = TERRAIN_ENCODING.get(terrain, -1)
    features["r_penetrometre"] = course.penetrometre_valeur or 0.0

    # Allocation (niveau de la course)
    features["r_allocation"] = course.montant_prix or 0

    # Position de corde du participant
    features["r_place_corde"] = participant.place_corde or 0

    # Poids porté
    features["r_poids"] = participant.handicap_poids or 0.0
    features["r_handicap_valeur"] = participant.handicap_valeur or 0.0

    # Âge et sexe du cheval
    features["r_age"] = participant.age or 0
    features["r_sexe"] = {"MALES": 0, "FEMELLES": 1, "HONGRES": 2}.get(
        participant.sexe, -1
    )

    # Est un inédit (premier départ)
    features["r_inedit"] = 1 if participant.est_inedit else 0

    # Oeillères
    features["r_oeilleres"] = 0 if participant.oeilleres == "SANS_OEILLERES" else 1

    # Type de piste (herbe, sable, PSF)
    type_piste = getattr(course, "type_piste", None) or ""
    features["r_type_piste"] = {"HERBE": 0, "SABLE": 1, "PSF": 2}.get(
        type_piste.upper() if type_piste else "", -1
    )

    # Stats carrière du participant (gains, victoires, placements)
    features["r_nb_victoires_carriere"] = participant.nombre_victoires or 0
    features["r_nb_places_carriere"] = participant.nombre_places or 0
    features["r_nb_places_2"] = participant.nombre_places_second or 0
    features["r_nb_places_3"] = participant.nombre_places_troisieme or 0
    features["r_gains_victoires"] = participant.gains_victoires or 0
    features["r_gains_place"] = participant.gains_place or 0
    features["r_gains_annee"] = participant.gains_annee_en_cours or 0
    features["r_gains_annee_prec"] = participant.gains_annee_precedente or 0

    # Ratio gains année en cours vs précédente (tendance)
    ga = participant.gains_annee_en_cours or 0
    gp = participant.gains_annee_precedente or 0
    features["r_gains_tendance"] = ga / (gp + 1)  # +1 pour éviter /0

    # Jument pleine (rare mais impactant)
    features["r_jument_pleine"] = 1 if getattr(participant, "jument_pleine", False) else 0

    return features


def compute_market_features(
    participant: Participant,
    all_participants: list[Participant],
) -> dict:
    """
    Calcule les features de marché (cotes) pour un participant.

    Args:
        participant: le participant cible
        all_participants: tous les participants de la même course

    Returns:
        Dict de features avec préfixe "m_"
    """
    features = {}

    cote = participant.cote_direct or participant.cote_probable
    features["m_cote"] = cote or 0.0

    # Probabilité implicite de la cote (1/cote)
    if cote and cote > 0:
        features["m_proba_implicite"] = 1.0 / cote
    else:
        features["m_proba_implicite"] = 0.0

    # Rang dans les cotes (1 = favori)
    cotes = []
    for p in all_participants:
        c = p.cote_direct or p.cote_probable
        if c and c > 0:
            cotes.append((p.num_pmu, c))
    cotes.sort(key=lambda x: x[1])

    rang = 0
    for i, (num, c) in enumerate(cotes, 1):
        if num == participant.num_pmu:
            rang = i
            break
    features["m_rang_cote"] = rang
    features["m_est_favori"] = 1 if participant.est_favori else 0

    # Nombre de favoris serrés (cotes < 5.0)
    features["m_nb_favoris_serres"] = sum(1 for _, c in cotes if c < 5.0)

    # Écart entre la cote du favori et la cote du cheval
    if cotes and cote and cote > 0:
        cote_favori = cotes[0][1]
        features["m_ecart_favori"] = cote - cote_favori
    else:
        features["m_ecart_favori"] = 0.0

    # Concentration du marché : somme des probas implicites des 3 premiers
    if len(cotes) >= 3:
        top3_proba = sum(1.0 / c for _, c in cotes[:3])
        features["m_concentration_top3"] = top3_proba
    else:
        features["m_concentration_top3"] = 0.0

    return features
