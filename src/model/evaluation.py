"""
Évaluation des modèles — métriques orientées paris hippiques.

On ne se contente pas de l'accuracy : ce qui compte c'est le ROI.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def compute_roi_at_threshold(
    df_val: pd.DataFrame,
    y_pred_proba: np.ndarray,
    target: str = "target_win",
    threshold: float = 0.0,
    bet_type: str = "win",
) -> dict:
    """
    Calcule le ROI pour un seuil de confiance donné.

    Simule des paris à mise fixe (1€) sur chaque cheval dont la proba
    prédite dépasse le seuil.

    Args:
        df_val: DataFrame de validation avec colonnes cotes et targets
        y_pred_proba: probabilités prédites
        target: colonne cible
        threshold: seuil minimum de probabilité pour parier
        bet_type: "win" (gagnant) ou "place" (placé)

    Returns:
        Dict avec roi, nb_bets, nb_wins, profit, avg_odds
    """
    df = df_val.copy()
    df["pred_proba"] = y_pred_proba

    # Cote à utiliser
    cote_col = "m_cote"
    if cote_col not in df.columns:
        return {"roi": 0.0, "nb_bets": 0, "nb_wins": 0, "profit": 0.0}

    # Filtrer les paris au-dessus du seuil
    mask = df["pred_proba"] >= threshold
    bets = df[mask].copy()

    if len(bets) == 0:
        return {"roi": 0.0, "nb_bets": 0, "nb_wins": 0, "profit": 0.0}

    nb_bets = len(bets)
    total_mise = nb_bets  # 1€ par pari

    # Gains : si le cheval gagne (ou est placé), on récupère la cote
    if bet_type == "win":
        wins = bets[bets[target] == 1]
        total_gains = wins[cote_col].sum()
    else:
        # Pour les placés, la cote placé ≈ cote / 3 (approximation)
        wins = bets[bets["target_place"] == 1]
        total_gains = (wins[cote_col] / 3.0).sum()

    profit = total_gains - total_mise
    roi = (profit / total_mise) * 100 if total_mise > 0 else 0.0

    return {
        "roi": roi,
        "nb_bets": nb_bets,
        "nb_wins": len(wins),
        "win_rate": len(wins) / nb_bets * 100,
        "profit": profit,
        "avg_odds": bets[cote_col].mean(),
        "avg_proba": bets["pred_proba"].mean(),
    }


def compute_value_betting_roi(
    df_val: pd.DataFrame,
    y_pred_proba: np.ndarray,
    margin: float = 0.15,
) -> dict:
    """
    Calcule le ROI de la stratégie value betting.

    On parie quand : proba_modèle > (1/cote) * (1 + margin)
    C'est-à-dire quand le modèle pense que le cheval a plus de chances
    de gagner que ce que les cotes suggèrent.
    """
    df = df_val.copy()
    df["pred_proba"] = y_pred_proba

    cote_col = "m_cote"
    if cote_col not in df.columns:
        return {"roi": 0.0, "nb_bets": 0}

    # Probabilité implicite des cotes
    df["proba_cote"] = df[cote_col].apply(lambda c: 1.0 / c if c > 0 else 0)

    # Condition de value : proba modèle > proba cote * (1 + margin)
    df["is_value"] = df["pred_proba"] > df["proba_cote"] * (1 + margin)

    bets = df[df["is_value"]].copy()

    if len(bets) == 0:
        return {
            "roi": 0.0, "nb_bets": 0, "nb_wins": 0,
            "win_rate": 0.0, "profit": 0.0,
        }

    nb_bets = len(bets)
    wins = bets[bets["target_win"] == 1]
    total_gains = wins[cote_col].sum()
    profit = total_gains - nb_bets

    return {
        "roi": (profit / nb_bets) * 100,
        "nb_bets": nb_bets,
        "nb_wins": len(wins),
        "win_rate": len(wins) / nb_bets * 100,
        "profit": profit,
        "avg_odds": bets[cote_col].mean(),
        "avg_proba": bets["pred_proba"].mean(),
        "avg_edge": (bets["pred_proba"] - bets["proba_cote"]).mean(),
    }


def compute_feature_importance(result: dict, top_n: int = 20) -> pd.DataFrame:
    """
    Calcule le feature importance du modèle.

    Returns:
        DataFrame avec colonnes (feature, importance) trié par importance desc.
    """
    model = result["model"]
    feature_cols = result["feature_cols"]

    # Récupérer les importances selon le type de modèle
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "get_feature_importance"):
        importances = model.get_feature_importance()
    else:
        return pd.DataFrame(columns=["feature", "importance"])

    df = pd.DataFrame({
        "feature": feature_cols,
        "importance": importances,
    })
    df = df.sort_values("importance", ascending=False).head(top_n)
    df["importance_pct"] = (df["importance"] / df["importance"].sum() * 100).round(1)

    return df.reset_index(drop=True)


def evaluate_model(result: dict, margins: list[float] | None = None) -> dict:
    """
    Évaluation complète d'un modèle.

    Returns:
        Dict avec toutes les métriques
    """
    if margins is None:
        margins = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]

    df_val = result["df_val"]
    y_pred_proba = result["y_pred_proba"]
    target = result["target"]

    evaluation = {
        "base_metrics": result["metrics"],
        "algorithm": result["algorithm"],
        "target": target,
    }

    # ROI à différents seuils de confiance
    evaluation["roi_by_threshold"] = {}
    for thresh in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]:
        roi = compute_roi_at_threshold(df_val, y_pred_proba, target, threshold=thresh)
        evaluation["roi_by_threshold"][thresh] = roi

    # Value betting à différentes marges
    evaluation["value_betting"] = {}
    for margin in margins:
        vb = compute_value_betting_roi(df_val, y_pred_proba, margin=margin)
        evaluation["value_betting"][margin] = vb

    # Feature importance
    fi = compute_feature_importance(result)
    evaluation["feature_importance"] = fi

    return evaluation


def print_evaluation(evaluation: dict):
    """Affiche l'évaluation de manière lisible."""
    print("=" * 70)
    print(f"  Évaluation du modèle — {evaluation['algorithm']} — target: {evaluation['target']}")
    print("=" * 70)

    metrics = evaluation["base_metrics"]
    print(f"\n  Train: {metrics['train_size']} lignes | Val: {metrics['val_size']} lignes")
    print(f"  Log-loss : {metrics['log_loss']:.4f}")
    print(f"  AUC-ROC  : {metrics['auc_roc']:.4f}")

    print(f"\n  --- ROI par seuil de confiance (mise fixe 1€) ---")
    print(f"  {'Seuil':>8s}  {'Nb paris':>8s}  {'Wins':>6s}  {'Win%':>6s}  {'ROI%':>8s}  {'Profit':>8s}")
    for thresh, roi in evaluation["roi_by_threshold"].items():
        if roi["nb_bets"] > 0:
            print(
                f"  {thresh:>8.0%}  {roi['nb_bets']:>8d}  {roi['nb_wins']:>6d}  "
                f"{roi['win_rate']:>5.1f}%  {roi['roi']:>+7.1f}%  {roi['profit']:>+7.1f}€"
            )

    print(f"\n  --- Value Betting par marge de sécurité ---")
    print(f"  {'Marge':>8s}  {'Nb paris':>8s}  {'Wins':>6s}  {'Win%':>6s}  {'ROI%':>8s}  {'Profit':>8s}")
    for margin, vb in evaluation["value_betting"].items():
        if vb["nb_bets"] > 0:
            print(
                f"  {margin:>8.0%}  {vb['nb_bets']:>8d}  {vb['nb_wins']:>6d}  "
                f"{vb['win_rate']:>5.1f}%  {vb['roi']:>+7.1f}%  {vb['profit']:>+7.1f}€"
            )

    print(f"\n  --- Top 20 Feature Importance ---")
    fi = evaluation["feature_importance"]
    if len(fi) > 0:
        for _, row in fi.iterrows():
            bar = "█" * int(row["importance_pct"] / 2)
            print(f"  {row['feature']:40s}  {row['importance_pct']:5.1f}%  {bar}")

    print("=" * 70)
