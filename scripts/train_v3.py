"""
Entraîne les 3 modèles V3 (LightGBM, XGBoost, CatBoost) sur target_place.

Sauvegarde :
  models/model_v3_lgb.pkl
  models/model_v3_xgb.pkl
  models/model_v3_cb.pkl

Usage :
    python scripts/train_v3.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import logging
from datetime import date

from dateutil.relativedelta import relativedelta

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")
logger = logging.getLogger("train_v3")

from src.features.builder import build_training_set
from src.model.trainer import train_model, save_model


ALGOS = {
    "lightgbm": "model_v3_lgb",
    "xgboost": "model_v3_xgb",
    "catboost": "model_v3_cb",
}

TARGET = "target_place"


def main():
    logger.info("=== Entraînement V3 (target_place, 3 modèles) ===")

    # 1. Construire le dataset complet
    logger.info("Construction du dataset…")
    df = build_training_set()
    logger.info(f"Dataset : {len(df)} lignes, dates {df['id_date'].min()} → {df['id_date'].max()}")

    # 2. Split : tout sauf les 3 derniers mois pour le train
    max_date = df["id_date"].max()
    train_end = max_date - relativedelta(months=3)
    logger.info(f"Train end : {train_end} (validation : {train_end} → {max_date})")

    # 3. Entraîner chaque algo
    for algo, model_name in ALGOS.items():
        logger.info(f"\n{'='*50}")
        logger.info(f"Entraînement {algo} sur {TARGET}…")
        try:
            result = train_model(
                df,
                target=TARGET,
                algorithm=algo,
                train_end=train_end,
            )
            path = save_model(result, name=model_name)
            logger.info(f"  → Sauvegardé : {path}")
            logger.info(f"  → AUC-ROC : {result['metrics']['auc_roc']:.4f}")
            logger.info(f"  → Log-loss : {result['metrics']['log_loss']:.4f}")
        except Exception as e:
            logger.error(f"Erreur {algo} : {e}", exc_info=True)

    logger.info("\n=== Entraînement V3 terminé ===")


if __name__ == "__main__":
    main()
