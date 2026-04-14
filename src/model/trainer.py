"""
Entraînement des modèles de prédiction.

Supporte LightGBM, XGBoost, CatBoost et un ensemble (stacking).
Split temporel obligatoire pour éviter le data leakage.
"""

import logging
import pickle
from datetime import date, datetime, timedelta

from dateutil.relativedelta import relativedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.builder import build_training_set, get_feature_columns

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)


# ──────────────────────────────────────────────
# Split temporel
# ──────────────────────────────────────────────

def temporal_split(
    df: pd.DataFrame,
    train_end: date,
    val_start: date | None = None,
    val_end: date | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split temporel strict : train < train_end, val entre val_start et val_end.

    Args:
        df: dataset complet avec colonne "id_date"
        train_end: dernière date d'entraînement (exclue)
        val_start: première date de validation (défaut: train_end)
        val_end: dernière date de validation (défaut: fin du dataset)

    Returns:
        (df_train, df_val)
    """
    if val_start is None:
        val_start = train_end

    df_train = df[df["id_date"] < train_end].copy()

    if val_end:
        df_val = df[(df["id_date"] >= val_start) & (df["id_date"] <= val_end)].copy()
    else:
        df_val = df[df["id_date"] >= val_start].copy()

    logger.info(
        f"Split temporel : train={len(df_train)} lignes "
        f"(jusqu'au {train_end}), val={len(df_val)} lignes"
    )
    return df_train, df_val


def walk_forward_splits(
    df: pd.DataFrame,
    train_months: int = 12,
    val_months: int = 3,
    step_months: int = 3,
) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """
    Génère des splits walk-forward pour la validation.

    Ex: train sur 12 mois, valider sur 3 mois, avancer de 3 mois.
    """
    dates = sorted(df["id_date"].unique())
    if len(dates) < 2:
        return []

    min_date = dates[0]
    max_date = dates[-1]

    splits = []
    train_start = min_date

    while True:
        train_end = train_start + relativedelta(months=train_months)
        val_end = train_end + relativedelta(months=val_months)

        if train_end > max_date:
            break

        df_train, df_val = temporal_split(df, train_end, val_end=val_end)

        if len(df_train) > 0 and len(df_val) > 0:
            splits.append((df_train, df_val))
            logger.info(
                f"  Fold: train {train_start}→{train_end} ({len(df_train)}), "
                f"val {train_end}→{val_end} ({len(df_val)})"
            )

        # Avancer
        train_start = train_start + relativedelta(months=step_months)

    logger.info(f"Walk-forward : {len(splits)} folds générés")
    return splits


# ──────────────────────────────────────────────
# Entraînement des modèles
# ──────────────────────────────────────────────

def _train_lightgbm(X_train, y_train, X_val, y_val, params=None):
    """Entraîne un modèle LightGBM."""
    import lightgbm as lgb

    default_params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "boosting_type": "gbdt",
        "num_leaves": 31,              # réduit (était 63) — anti-overfitting
        "learning_rate": 0.03,          # réduit — apprentissage plus lent mais stable
        "feature_fraction": 0.7,        # réduit — plus de diversité
        "bagging_fraction": 0.7,        # réduit — plus de diversité
        "bagging_freq": 5,
        "min_child_samples": 50,        # ajouté — feuilles plus larges
        "reg_alpha": 0.1,              # ajouté — régularisation L1
        "reg_lambda": 1.0,             # ajouté — régularisation L2
        "max_depth": 6,                 # ajouté — limiter profondeur
        "verbose": -1,
        "n_estimators": 2000,           # plus d'arbres (compensé par early stopping)
        "n_jobs": 2,                    # limité pour économiser la mémoire
        "random_state": 42,
    }
    if params:
        default_params.update(params)

    n_estimators = default_params.pop("n_estimators", 1000)
    model = lgb.LGBMClassifier(n_estimators=n_estimators, **default_params)

    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    return model


def _train_xgboost(X_train, y_train, X_val, y_val, params=None):
    """Entraîne un modèle XGBoost."""
    import xgboost as xgb

    default_params = {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "max_depth": 6,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "n_estimators": 1000,
        "random_state": 42,
        "verbosity": 0,
    }
    if params:
        default_params.update(params)

    model = xgb.XGBClassifier(
        early_stopping_rounds=50,
        **default_params,
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )
    return model


def _train_catboost(X_train, y_train, X_val, y_val, params=None):
    """Entraîne un modèle CatBoost."""
    from catboost import CatBoostClassifier

    default_params = {
        "iterations": 1000,
        "learning_rate": 0.05,
        "depth": 6,
        "loss_function": "Logloss",
        "verbose": 0,
        "random_seed": 42,
        "early_stopping_rounds": 50,
    }
    if params:
        default_params.update(params)

    model = CatBoostClassifier(**default_params)
    model.fit(
        X_train, y_train,
        eval_set=(X_val, y_val),
    )
    return model


TRAINERS = {
    "lightgbm": _train_lightgbm,
    "xgboost": _train_xgboost,
    "catboost": _train_catboost,
}


def train_model(
    df: pd.DataFrame,
    target: str = "target_win",
    algorithm: str = "lightgbm",
    train_end: date | None = None,
    val_end: date | None = None,
    params: dict | None = None,
) -> dict:
    """
    Entraîne un modèle sur le dataset.

    Args:
        df: dataset avec features et targets
        target: colonne cible ("target_win" ou "target_place")
        algorithm: "lightgbm", "xgboost" ou "catboost"
        train_end: date de fin d'entraînement (le reste = validation)
        val_end: date de fin de validation (None = tout le reste)
        params: hyperparamètres custom

    Returns:
        Dict avec : model, feature_cols, metrics, algorithm, target
    """
    feature_cols = get_feature_columns(df)

    # Filtrer les lignes sans target — utiliser une vue si possible
    mask = df[target].notna()
    df_clean = df[mask]

    # Split temporel
    if train_end is None:
        # Par défaut : 80% train, 20% val (en respectant l'ordre temporel)
        dates = sorted(df_clean["id_date"].unique())
        split_idx = int(len(dates) * 0.8)
        train_end = dates[split_idx]

    df_train, df_val = temporal_split(df_clean, train_end, val_end=val_end)

    if len(df_train) < 100:
        raise ValueError(f"Pas assez de données d'entraînement ({len(df_train)} lignes)")
    if len(df_val) < 50:
        raise ValueError(f"Pas assez de données de validation ({len(df_val)} lignes)")

    X_train = df_train[feature_cols].values
    y_train = df_train[target].values
    X_val = df_val[feature_cols].values
    y_val = df_val[target].values

    logger.info(
        f"Entraînement {algorithm} sur {len(X_train)} lignes, "
        f"validation sur {len(X_val)} lignes, target={target}"
    )

    # Entraîner
    trainer = TRAINERS.get(algorithm)
    if not trainer:
        raise ValueError(f"Algorithme inconnu : {algorithm}. Choix : {list(TRAINERS.keys())}")

    model = trainer(X_train, y_train, X_val, y_val, params)

    # Prédictions sur validation
    y_pred_proba = model.predict_proba(X_val)[:, 1]

    # Métriques de base
    from sklearn.metrics import log_loss, roc_auc_score

    metrics = {
        "train_size": len(X_train),
        "val_size": len(X_val),
        "log_loss": log_loss(y_val, y_pred_proba),
        "auc_roc": roc_auc_score(y_val, y_pred_proba),
        "target_rate_train": y_train.mean(),
        "target_rate_val": y_val.mean(),
    }

    logger.info(f"  Log-loss : {metrics['log_loss']:.4f}")
    logger.info(f"  AUC-ROC  : {metrics['auc_roc']:.4f}")

    # Calibration (isotonic regression si assez de données, sinon Platt/sigmoid)
    # sklearn 1.8+ : cv="prefit" supprimé, on calibre manuellement
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression as LR

    cal_method = "isotonic" if len(X_val) >= 1000 else "sigmoid"
    try:
        if cal_method == "isotonic":
            calibrator = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip")
            calibrator.fit(y_pred_proba, y_val)
            y_cal_proba = calibrator.predict(y_pred_proba)
        else:
            lr = LR()
            lr.fit(y_pred_proba.reshape(-1, 1), y_val)
            y_cal_proba = lr.predict_proba(y_pred_proba.reshape(-1, 1))[:, 1]

        cal_logloss = log_loss(y_val, y_cal_proba)
        cal_auc = roc_auc_score(y_val, y_cal_proba)
        logger.info(f"  Calibration ({cal_method}) : log-loss {cal_logloss:.4f}, AUC {cal_auc:.4f}")

        if cal_logloss < metrics["log_loss"]:
            logger.info(f"  → Calibration retenue (log-loss {metrics['log_loss']:.4f} → {cal_logloss:.4f})")
            # Sauvegarder le calibrateur séparément (le modèle de base reste intact)
            metrics["log_loss"] = cal_logloss
            metrics["auc_roc"] = cal_auc
            metrics["calibrated"] = True
            metrics["calibrator"] = calibrator
            metrics["cal_method"] = cal_method
            y_pred_proba = y_cal_proba
        else:
            logger.info(f"  → Calibration rejetée (pas d'amélioration)")
            metrics["calibrated"] = False
    except Exception as e:
        logger.warning(f"  Calibration échouée : {e}")
        metrics["calibrated"] = False

    return {
        "model": model,
        "feature_cols": feature_cols,
        "metrics": metrics,
        "algorithm": algorithm,
        "target": target,
        "train_end": train_end,
        "df_val": df_val,
        "y_pred_proba": y_pred_proba,
    }


def train_ensemble(
    df: pd.DataFrame,
    target: str = "target_win",
    train_end: date | None = None,
) -> dict:
    """
    Entraîne un ensemble (moyenne) de LightGBM + XGBoost + CatBoost.
    """
    results = {}
    for algo in ("lightgbm", "xgboost", "catboost"):
        try:
            logger.info(f"=== Entraînement {algo} ===")
            results[algo] = train_model(df, target=target, algorithm=algo, train_end=train_end)
        except Exception as e:
            logger.error(f"Erreur avec {algo}: {e}")

    if not results:
        raise ValueError("Aucun modèle n'a pu être entraîné")

    return results


# ──────────────────────────────────────────────
# Sauvegarde / chargement
# ──────────────────────────────────────────────

def save_model(result: dict, name: str = "model_v2") -> Path:
    """Sauvegarde le résultat d'entraînement (modèle + métadonnées + calibrateur)."""
    path = MODELS_DIR / f"{name}.pkl"
    metrics = result["metrics"]
    to_save = {
        "model": result["model"],
        "feature_cols": result["feature_cols"],
        "algorithm": result["algorithm"],
        "target": result["target"],
        "metrics": {k: v for k, v in metrics.items() if k not in ("calibrator",)},
        "train_end": result["train_end"],
        "saved_at": datetime.now().isoformat(),
        "calibrator": metrics.get("calibrator"),
        "cal_method": metrics.get("cal_method"),
    }
    with open(path, "wb") as f:
        pickle.dump(to_save, f)
    logger.info(f"Modèle sauvegardé : {path}")
    return path


def load_model(name: str = "model_v2") -> dict:
    """Charge un modèle sauvegardé."""
    path = MODELS_DIR / f"{name}.pkl"
    with open(path, "rb") as f:
        data = pickle.load(f)
    logger.info(f"Modèle chargé : {path} ({data['algorithm']}, target={data['target']})")
    return data
