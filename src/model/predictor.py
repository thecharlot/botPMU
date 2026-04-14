"""
Prédiction sur de nouvelles courses.

Charge un modèle entraîné et génère des prédictions + rankings.
"""

import logging
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.builder import build_prediction_set, get_feature_columns
from src.model.trainer import load_model

logger = logging.getLogger(__name__)


def predict_races_ensemble(
    target_date: date,
    model_names: list[str] | None = None,
    disciplines: list[str] | None = None,
) -> pd.DataFrame:
    """
    Génère les prédictions en mode ensemble (moyenne de plusieurs modèles).

    Args:
        target_date: date des courses
        model_names: noms des modèles à charger (défaut: V3 lgb+xgb+cb)
        disciplines: filtre disciplines (None = toutes)

    Returns:
        DataFrame avec pred_proba (moyenne), pred_rank, value_edge
    """
    if model_names is None:
        model_names = ["model_v3_lgb", "model_v3_xgb", "model_v3_cb"]

    # Construire les features une seule fois
    df = build_prediction_set(target_date, disciplines=disciplines)
    if df.empty:
        logger.warning(f"Aucune course trouvée pour le {target_date}")
        return df

    probas = []
    for name in model_names:
        model_data = load_model(name)
        model = model_data["model"]
        feature_cols = model_data["feature_cols"]

        X = df[feature_cols].values
        raw_proba = model.predict_proba(X)[:, 1]

        # Appliquer la calibration si disponible
        calibrator = model_data.get("calibrator")
        if calibrator is not None:
            cal_method = model_data.get("cal_method", "isotonic")
            if cal_method == "isotonic":
                raw_proba = calibrator.predict(raw_proba)
            else:
                raw_proba = calibrator.predict_proba(raw_proba.reshape(-1, 1))[:, 1]
            logger.info(f"Calibration {cal_method} appliquée ({name})")

        probas.append(raw_proba)

    # Moyenne des probas
    df["pred_proba"] = np.mean(probas, axis=0)
    logger.info(f"Ensemble : {len(model_names)} modèles moyennés")

    # Ranking par course
    df["pred_rank"] = df.groupby(["id_reunion", "id_course"])["pred_proba"].rank(
        ascending=False, method="min"
    ).astype(int)

    # Value edge
    if "m_proba_implicite" in df.columns:
        df["value_edge"] = df["pred_proba"] - df["m_proba_implicite"]
    else:
        df["value_edge"] = 0.0

    df = df.sort_values(
        ["id_reunion", "id_course", "pred_proba"],
        ascending=[True, True, False],
    )

    logger.info(
        f"Prédictions pour le {target_date} : "
        f"{len(df)} participants dans "
        f"{df[['id_reunion', 'id_course']].drop_duplicates().shape[0]} courses"
    )

    return df


def predict_races(
    target_date: date,
    model_name: str = "model_v2",
    disciplines: list[str] | None = None,
) -> pd.DataFrame:
    """
    Génère les prédictions pour toutes les courses d'une date.

    Args:
        target_date: date des courses
        model_name: nom du modèle à charger
        disciplines: filtre disciplines (None = toutes)

    Returns:
        DataFrame avec les prédictions, trié par course puis proba desc.
        Colonnes ajoutées : pred_proba, pred_rank, value_edge
    """
    # Charger le modèle
    model_data = load_model(model_name)
    model = model_data["model"]
    feature_cols = model_data["feature_cols"]

    # Construire les features
    df = build_prediction_set(target_date, disciplines=disciplines)

    if df.empty:
        logger.warning(f"Aucune course trouvée pour le {target_date}")
        return df

    # Prédire
    X = df[feature_cols].values
    raw_proba = model.predict_proba(X)[:, 1]

    # Appliquer la calibration si disponible
    calibrator = model_data.get("calibrator")
    if calibrator is not None:
        cal_method = model_data.get("cal_method", "isotonic")
        if cal_method == "isotonic":
            df["pred_proba"] = calibrator.predict(raw_proba)
        else:
            df["pred_proba"] = calibrator.predict_proba(raw_proba.reshape(-1, 1))[:, 1]
        logger.info(f"Calibration {cal_method} appliquée aux prédictions")
    else:
        df["pred_proba"] = raw_proba

    # Ranking par course
    df["pred_rank"] = df.groupby(["id_reunion", "id_course"])["pred_proba"].rank(
        ascending=False, method="min"
    ).astype(int)

    # Value edge : proba modèle - proba implicite des cotes
    if "m_proba_implicite" in df.columns:
        df["value_edge"] = df["pred_proba"] - df["m_proba_implicite"]
    else:
        df["value_edge"] = 0.0

    # Trier par réunion, course, puis proba décroissante
    df = df.sort_values(
        ["id_reunion", "id_course", "pred_proba"],
        ascending=[True, True, False],
    )

    logger.info(
        f"Prédictions pour le {target_date} : "
        f"{len(df)} participants dans "
        f"{df[['id_reunion', 'id_course']].drop_duplicates().shape[0]} courses"
    )

    return df


def get_value_bets(
    df_predictions: pd.DataFrame,
    margin: float = 0.15,
    max_bets: int | None = None,
) -> pd.DataFrame:
    """
    Filtre les paris value à partir des prédictions.

    Args:
        df_predictions: DataFrame de predict_races()
        margin: marge de sécurité (ex: 0.15 = 15%)
        max_bets: nombre max de paris (None = tous)

    Returns:
        DataFrame filtré avec les paris value, triés par edge décroissant
    """
    df = df_predictions.copy()

    # Condition value : proba modèle > proba cote * (1 + margin)
    df["proba_cote"] = df["m_cote"].apply(lambda c: 1.0 / c if c and c > 0 else 0)
    df["is_value"] = df["pred_proba"] > df["proba_cote"] * (1 + margin)

    value_bets = df[df["is_value"]].copy()
    value_bets = value_bets.sort_values("value_edge", ascending=False)

    if max_bets:
        value_bets = value_bets.head(max_bets)

    logger.info(f"Value bets trouvés : {len(value_bets)} (marge {margin:.0%})")

    return value_bets


def format_predictions_table(df: pd.DataFrame) -> str:
    """
    Formate les prédictions en tableau lisible.

    Returns:
        String formatée pour affichage console.
    """
    if df.empty:
        return "Aucune prédiction disponible."

    lines = []
    current_course = None

    for _, row in df.iterrows():
        course_key = (row.get("id_reunion"), row.get("id_course"))
        if course_key != current_course:
            current_course = course_key
            hippo = row.get("id_hippodrome", "?")
            dist = row.get("r_distance", 0)
            nb_part = row.get("r_nb_partants", 0)
            lines.append("")
            lines.append(
                f"  R{row['id_reunion']}C{row['id_course']} — {hippo} "
                f"({dist}m, {nb_part} partants)"
            )
            lines.append(
                f"  {'Rang':>4s}  {'N°':>3s}  {'Cheval':<20s}  {'Jockey':<18s}  "
                f"{'Cote':>6s}  {'Proba':>6s}  {'Edge':>7s}"
            )
            lines.append("  " + "-" * 75)

        cote = row.get("m_cote", 0)
        proba = row.get("pred_proba", 0)
        edge = row.get("value_edge", 0)
        nom = str(row.get("id_cheval", "?"))[:20]
        jockey = str(row.get("id_jockey", "?"))[:18]

        edge_str = f"{edge:+.1%}" if edge else "  —"
        lines.append(
            f"  {row['pred_rank']:>4d}  {row['id_num_pmu']:>3d}  {nom:<20s}  {jockey:<18s}  "
            f"{cote:>6.1f}  {proba:>5.1%}  {edge_str:>7s}"
        )

    return "\n".join(lines)
