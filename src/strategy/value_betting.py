"""
Stratégies de sélection de paris.

Chaque stratégie prend un DataFrame de prédictions et retourne
un DataFrame filtré avec les paris à jouer.
"""

import logging

import pandas as pd

logger = logging.getLogger(__name__)


def strategy_value_betting(
    df: pd.DataFrame,
    margin: float = 0.15,
) -> pd.DataFrame:
    """
    Stratégie Value Betting.

    On parie quand le modèle estime une probabilité supérieure
    à ce que les cotes suggèrent (avec une marge de sécurité).

    Condition : pred_proba > (1/cote) × (1 + margin)

    En gros : on ne joue que quand on pense avoir un avantage
    d'au moins 15% par rapport aux bookmakers.
    """
    df = df.copy()

    # Probabilité implicite des cotes
    df["proba_cote"] = df["m_cote"].apply(lambda c: 1.0 / c if c and c > 0 else 0)

    # Edge = avantage du modèle sur les cotes
    df["edge"] = df["pred_proba"] - df["proba_cote"]

    # Condition value
    df["is_value"] = df["pred_proba"] > df["proba_cote"] * (1 + margin)

    bets = df[df["is_value"]].copy()
    bets = bets.sort_values("edge", ascending=False)

    logger.debug(f"Value betting (marge {margin:.0%}) : {len(bets)} paris sélectionnés")
    return bets


def strategy_top_confidence(
    df: pd.DataFrame,
    min_confidence: float = 0.20,
    max_bets_per_day: int = 5,
) -> pd.DataFrame:
    """
    Stratégie Top Confidence.

    On ne joue que les chevaux pour lesquels le modèle est le plus confiant,
    limité à un nombre max de paris par jour.
    """
    df = df.copy()

    # Filtrer sur le seuil de confiance
    bets = df[df["pred_proba"] >= min_confidence].copy()

    # Ne garder que le top par jour
    bets = bets.sort_values("pred_proba", ascending=False)
    bets = bets.head(max_bets_per_day)

    logger.debug(f"Top confidence (>{min_confidence:.0%}) : {len(bets)} paris")
    return bets


def strategy_confidence_cote(
    df: pd.DataFrame,
    min_confidence: float = 0.15,
    min_cote: float = 3.0,
    max_bets_per_day: int = 5,
) -> pd.DataFrame:
    """
    Stratégie Confiance + Cote minimum.

    Combine la confiance du modèle avec un filtre sur la cote minimum.
    L'idée : on ne joue que les chevaux pour lesquels le modèle est confiant
    ET qui ont une cote assez élevée pour être rentable.

    Cela évite le piège des favoris (cote <2) qui gagnent souvent
    mais ne rapportent pas assez.
    """
    df = df.copy()

    # Filtrer : confiance haute + cote intéressante
    bets = df[
        (df["pred_proba"] >= min_confidence) &
        (df["m_cote"] >= min_cote)
    ].copy()

    # Trier par expected value (proba × cote)
    bets["expected_value"] = bets["pred_proba"] * bets["m_cote"]
    bets = bets.sort_values("expected_value", ascending=False)

    # Limiter par jour
    if max_bets_per_day and max_bets_per_day > 0:
        bets = bets.groupby("id_date").head(max_bets_per_day)

    logger.debug(
        f"Confidence+Cote (conf>{min_confidence:.0%}, cote>{min_cote}) : {len(bets)} paris"
    )
    return bets


def _estimate_place_odds(df: pd.DataFrame) -> pd.Series:
    """Estime la cote placé avec le modèle GBR si disponible, sinon cote/3."""
    import pickle
    from pathlib import Path
    import numpy as np

    model_path = Path(__file__).resolve().parents[2] / "models" / "place_odds_estimator.pkl"
    if model_path.exists():
        try:
            with open(model_path, "rb") as f:
                data = pickle.load(f)
            model = data["model"]
            disc_map = data["disc_map"]

            cote = df["m_cote"].values
            nb_partants = df["r_nb_partants"].values if "r_nb_partants" in df.columns else np.full(len(df), 10)
            discipline = df["r_discipline"].values if "r_discipline" in df.columns else np.zeros(len(df))
            distance = df["r_distance"].values if "r_distance" in df.columns else np.full(len(df), 2400)

            X = np.column_stack([
                cote,
                np.log(np.clip(cote, 1.01, None)),
                nb_partants,
                discipline,
                distance,
                cote * nb_partants,
                1.0 / np.clip(cote, 0.01, None),
            ])
            estimated = model.predict(X)
            # Plancher à 1.1 (un rapport placé ne peut pas être < 1)
            estimated = np.clip(estimated, 1.1, None)
            logger.debug(f"Cote placé estimée via modèle GBR (moy={estimated.mean():.2f})")
            return pd.Series(estimated, index=df.index)
        except Exception as e:
            logger.warning(f"Erreur modèle place_odds_estimator: {e}, fallback cote/3")

    return df["m_cote"] / 3.0


def strategy_ev(
    df: pd.DataFrame,
    min_ev: float = 0.05,
    min_proba: float = 0.08,
    min_cote: float = 3.0,
    max_cote: float = 10.0,
    max_bets_per_day: int = 5,
    place_mode: bool = False,
) -> pd.DataFrame:
    """
    Stratégie Expected Value — basée sur la littérature académique.

    Ne parie que quand l'edge estimé (EV) est positif et suffisant.
    Filtre la zone de cotes optimale.

    EV = proba_modèle × cote - 1
    Edge minimum recommandé : 5% (Wharton study).

    En mode placé (place_mode=True), la cote placé est estimée
    par un modèle GBR entraîné sur 118k rapports INTERNET réels.

    Ref: Benter (1994), Betwise feasibility study, NBER longshot bias.
    """
    df = df.copy()

    # Cote effective (gagnant ou placé estimé)
    if place_mode:
        # cote/3 : approximation simple mais fiable (GBR surestimait)
        df["cote_eff"] = df["m_cote"] / 3.0
    else:
        df["cote_eff"] = df["m_cote"]

    # Calcul de l'EV
    df["ev"] = df["pred_proba"] * df["cote_eff"] - 1

    # Filtres combinés
    bets = df[
        (df["ev"] >= min_ev) &                  # edge minimum 5%
        (df["pred_proba"] >= min_proba) &        # confiance minimum 8%
        (df["cote_eff"] >= min_cote) &           # pas de favoris
        (df["cote_eff"] <= max_cote)             # pas d'outsiders extrêmes
    ].copy()

    # Trier par EV décroissant (meilleurs paris en premier)
    bets = bets.sort_values("ev", ascending=False)

    # Limiter par jour
    if max_bets_per_day and max_bets_per_day > 0:
        bets = bets.groupby("id_date").head(max_bets_per_day)

    logger.debug(
        f"EV strategy (ev>{min_ev:.0%}, cote {min_cote}-{max_cote}) : {len(bets)} paris"
    )
    return bets


def strategy_filtered(
    df: pd.DataFrame,
    disciplines: list[str] | None = None,
    min_partants: int = 8,
    max_partants: int = 16,
    min_confidence: float = 0.15,
) -> pd.DataFrame:
    """
    Stratégie avec filtrage sur les conditions de course.

    Se concentre sur certaines disciplines et des champs
    de taille moyenne (ni trop petit, ni trop gros).
    """
    df = df.copy()

    # Filtrer discipline
    if disciplines:
        discipline_codes = {
            "TROT_ATTELE": 1, "TROT_MONTE": 2, "PLAT": 0,
            "STEEPLE": 3, "HAIES": 4,
        }
        codes = [discipline_codes.get(d, -1) for d in disciplines]
        df = df[df["r_discipline"].isin(codes)]

    # Filtrer nombre de partants
    df = df[(df["r_nb_partants"] >= min_partants) & (df["r_nb_partants"] <= max_partants)]

    # Filtrer confiance
    df = df[df["pred_proba"] >= min_confidence]

    bets = df.sort_values("pred_proba", ascending=False)

    logger.debug(f"Filtrage : {len(bets)} paris sélectionnés")
    return bets


# Registre des stratégies disponibles
STRATEGIES = {
    "value_betting": strategy_value_betting,
    "top_confidence": strategy_top_confidence,
    "confidence_cote": strategy_confidence_cote,
    "ev": strategy_ev,
    "filtered": strategy_filtered,
}
