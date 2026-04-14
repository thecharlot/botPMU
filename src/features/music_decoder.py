"""
Décodeur de musique PMU.

La musique PMU encode l'historique des dernières courses d'un cheval.
Format : "1p2a3s0p(24)DpTp..."

Chaque entrée = position + code discipline :
  - Chiffre 1-9 : position à l'arrivée
  - 0 : non placé (au-delà du 9e)
  - D : disqualifié
  - T : tombé
  - A : arrêté
  - R : refusé (obstacle)
  - Ret : rétrogradé

Code discipline après le chiffre :
  - p : plat
  - a : trot attelé
  - m : trot monté
  - s : steeple-chase (obstacle)
  - h : haies
  - c : cross-country

(XX) : année de la course si elle date de l'année précédente ou avant.
"""

import re


# Positions spéciales → on leur attribue une valeur numérique élevée
SPECIAL_POSITIONS = {
    "D": 20,   # disqualifié
    "T": 20,   # tombé
    "A": 20,   # arrêté
    "R": 20,   # refusé
    "Ret": 15, # rétrogradé
}

# Codes discipline
DISCIPLINE_MAP = {
    "p": "PLAT",
    "a": "TROT_ATTELE",
    "m": "TROT_MONTE",
    "s": "STEEPLE",
    "h": "HAIES",
    "c": "CROSS",
}

# Pattern pour parser chaque entrée de la musique
# Capture : position (chiffre, 0, D, T, A, R, Ret) + discipline (lettre)
_ENTRY_PATTERN = re.compile(
    r"(?:\(\d{2}\))?"          # année optionnelle (24), (25) — on la skippe
    r"(Ret|\d|[DTAR])"        # position
    r"([pamshc])?"             # discipline (optionnelle)
)


def decode_music(music: str | None) -> list[dict]:
    """
    Décode une musique PMU en liste de résultats.

    Args:
        music: chaîne de musique PMU, ex: "1p2a3s0p(24)DpTp"

    Returns:
        Liste de dicts ordonnée de la plus récente à la plus ancienne :
        [
            {"position": 1, "discipline": "PLAT", "raw": "1p"},
            {"position": 2, "discipline": "TROT_ATTELE", "raw": "2a"},
            ...
        ]
    """
    if not music:
        return []

    results = []
    for match in _ENTRY_PATTERN.finditer(music):
        pos_str = match.group(1)
        disc_code = match.group(2)

        # Position numérique
        if pos_str in SPECIAL_POSITIONS:
            position = SPECIAL_POSITIONS[pos_str]
        else:
            position = int(pos_str)
            if position == 0:
                position = 10  # "0" = au-delà du 9e, on met 10

        # Discipline
        discipline = DISCIPLINE_MAP.get(disc_code, "INCONNU") if disc_code else "INCONNU"

        results.append({
            "position": position,
            "discipline": discipline,
            "raw": match.group(0),
        })

    return results


def music_positions(music: str | None, n: int | None = None) -> list[int]:
    """
    Extrait les N dernières positions numériques de la musique.

    Args:
        music: chaîne de musique PMU
        n: nombre de positions à retourner (None = toutes)

    Returns:
        Liste de positions (1=1er, 2=2e, ..., 10=non placé, 20=DTA)
    """
    decoded = decode_music(music)
    positions = [entry["position"] for entry in decoded]
    if n is not None:
        positions = positions[:n]
    return positions


def music_stats(music: str | None, n: int | None = None) -> dict:
    """
    Calcule des statistiques à partir de la musique.

    Args:
        music: chaîne de musique PMU
        n: nombre de courses à considérer (None = toutes)

    Returns:
        Dict avec :
        - nb_courses: nombre de courses dans la musique
        - nb_victoires: nombre de 1ères places
        - nb_places: nombre de top 3
        - taux_victoire: ratio victoires/courses
        - taux_placement: ratio top3/courses
        - position_moyenne: moyenne des positions
        - derniere_position: position la plus récente
        - tendance: différence entre la moyenne des 3 premières et 3 dernières
    """
    positions = music_positions(music, n)

    if not positions:
        return {
            "nb_courses": 0,
            "nb_victoires": 0,
            "nb_places": 0,
            "taux_victoire": 0.0,
            "taux_placement": 0.0,
            "position_moyenne": 0.0,
            "derniere_position": 0,
            "tendance": 0.0,
        }

    nb = len(positions)
    victoires = sum(1 for p in positions if p == 1)
    places = sum(1 for p in positions if p <= 3)
    moy = sum(positions) / nb

    # Tendance : moyenne des 3 plus récentes vs 3 plus anciennes
    # Négatif = amélioration récente (positions plus basses = mieux)
    tendance = 0.0
    if nb >= 6:
        recent = sum(positions[:3]) / 3
        ancien = sum(positions[-3:]) / 3
        tendance = recent - ancien

    return {
        "nb_courses": nb,
        "nb_victoires": victoires,
        "nb_places": places,
        "taux_victoire": victoires / nb,
        "taux_placement": places / nb,
        "position_moyenne": moy,
        "derniere_position": positions[0],
        "tendance": tendance,
    }
