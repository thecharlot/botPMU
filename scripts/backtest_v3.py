"""
Backtest v3 — améliorations complètes :
1. target_win vs target_place
2. Ensemble (LightGBM + XGBoost + CatBoost)
3. Sélectivité accrue (1-2 paris/jour, edge >15%)
4. Nouvelles features (type piste, gains carrière, etc.)

Optimisé pour la parallélisation :
- Dataset construit une seule fois (multiprocessing)
- Folds pré-calculés une seule fois
- Modèles cachés par (fold, target, algo) → pas d'entraînement redondant
- Algos entraînés en parallèle (ThreadPoolExecutor) quand ensemble

Usage :
    python scripts/backtest_v3.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import logging
import time
from datetime import datetime, timedelta

from dateutil.relativedelta import relativedelta

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("v3")
logger.setLevel(logging.INFO)

from src.features.builder import build_training_set, get_feature_columns
from src.model.trainer import train_model
from src.strategy.backtest import _simulate_bets, compute_backtest_metrics
from src.strategy.kelly import STAKING_METHODS
from src.strategy.value_betting import STRATEGIES

import gc


# ── Pré-calcul des folds walk-forward ──────────────────────

def compute_folds(
    df: pd.DataFrame,
    train_months: int = 12,
    test_months: int = 3,
    step_months: int = 3,
) -> list[dict]:
    """Pré-calcule les bornes de dates des folds (sans stocker les DataFrames)."""
    dates = sorted(df["id_date"].unique())
    min_date, max_date = dates[0], dates[-1]

    folds = []
    current_start = min_date
    fold_num = 0

    while True:
        train_end = current_start + relativedelta(months=train_months)
        test_end = train_end + relativedelta(months=test_months)

        if train_end >= max_date:
            break

        fold_num += 1
        n_train = len(df[df["id_date"] < train_end])
        n_test = len(df[(df["id_date"] >= train_end) & (df["id_date"] <= test_end)])

        if n_train >= 100 and n_test >= 20:
            folds.append({
                "fold_num": fold_num,
                "train_end": train_end,
                "test_end": test_end,
            })

        current_start = current_start + relativedelta(months=step_months)

    return folds


# ── Entraînement avec cache de PROBAS (pas de modèles en RAM) ──────

def train_and_predict_for_fold(
    df: pd.DataFrame,
    fold: dict,
    feature_cols: list[str],
    needed_combos: set[tuple[str, str]],
    proba_cache: dict,
):
    """
    Pour chaque (target, algo), entraîne le modèle, prédit sur le test set,
    puis SUPPRIME le modèle pour économiser la RAM.
    Cache uniquement les probas (tableau numpy léger).
    """
    fold_num = fold["fold_num"]
    train_end = fold["train_end"]
    test_end = fold["test_end"]
    df_test = df[(df["id_date"] >= train_end) & (df["id_date"] <= test_end)]
    X_test = df_test[feature_cols].values

    to_train = [
        (target, algo) for target, algo in needed_combos
        if (fold_num, target, algo) not in proba_cache
    ]

    if not to_train:
        return

    logger.info(f"  Fold {fold_num}: entraînement de {len(to_train)} modèles…")

    # Ne passer que les données jusqu'à test_end pour économiser la RAM
    df_scope = df[df["id_date"] <= test_end]

    for target, algo in to_train:
        try:
            result = train_model(df_scope, target=target, algorithm=algo, train_end=train_end, val_end=test_end)
            model = result["model"]

            # Prédire immédiatement sur le test set
            raw_proba = model.predict_proba(X_test)[:, 1]

            # Appliquer calibration si disponible
            calibrator = result["metrics"].get("calibrator")
            cal_method = result["metrics"].get("cal_method", "isotonic")
            if calibrator is not None:
                if cal_method == "isotonic":
                    proba = calibrator.predict(raw_proba)
                else:
                    proba = calibrator.predict_proba(raw_proba.reshape(-1, 1))[:, 1]
            else:
                proba = raw_proba

            # Cacher SEULEMENT les probas (quelques Ko vs dizaines de Mo par modèle)
            proba_cache[(fold_num, target, algo)] = proba
            logger.info(f"    ✓ {algo} (target={target})")

            # Supprimer le modèle et le résultat pour libérer la mémoire
            del model, result
        except Exception as e:
            logger.warning(f"    ✗ {algo} (target={target}) failed: {e}")

        gc.collect()


def get_probas_for_config(
    fold: dict,
    target: str,
    algos: list[str],
    proba_cache: dict,
) -> np.ndarray | None:
    """
    Récupère les probas depuis le cache et fait la moyenne (ensemble).
    """
    fold_num = fold["fold_num"]
    probas = []
    for algo in algos:
        proba = proba_cache.get((fold_num, target, algo))
        if proba is not None:
            probas.append(proba)

    if not probas:
        return None

    return np.mean(probas, axis=0)


# ── Configurations ──────────────────────────────────────

CONFIGS = [
    # === TARGET WIN ===
    {
        "name": "win_ev5_flat1",
        "target": "target_win",
        "algos": ["lightgbm"],
        "strategy": "ev",
        "strategy_params": {"min_ev": 0.05, "min_proba": 0.08, "min_cote": 3.0, "max_cote": 99.0, "max_bets_per_day": 5},
        "staking": "fixed", "staking_params": {"amount": 1.0},
    },
    {
        "name": "win_ev15_2pd",
        "target": "target_win",
        "algos": ["lightgbm"],
        "strategy": "ev",
        "strategy_params": {"min_ev": 0.15, "min_proba": 0.10, "min_cote": 3.0, "max_cote": 99.0, "max_bets_per_day": 2},
        "staking": "fixed", "staking_params": {"amount": 1.0},
    },
    {
        "name": "win_ev25_1pd",
        "target": "target_win",
        "algos": ["lightgbm"],
        "strategy": "ev",
        "strategy_params": {"min_ev": 0.25, "min_proba": 0.10, "min_cote": 3.0, "max_cote": 99.0, "max_bets_per_day": 1},
        "staking": "fixed", "staking_params": {"amount": 1.0},
    },
    {
        "name": "win_ensemble_ev5",
        "target": "target_win",
        "algos": ["lightgbm", "xgboost", "catboost"],
        "strategy": "ev",
        "strategy_params": {"min_ev": 0.05, "min_proba": 0.08, "min_cote": 3.0, "max_cote": 99.0, "max_bets_per_day": 5},
        "staking": "fixed", "staking_params": {"amount": 1.0},
    },
    {
        "name": "win_ens_ev15_2pd",
        "target": "target_win",
        "algos": ["lightgbm", "xgboost", "catboost"],
        "strategy": "ev",
        "strategy_params": {"min_ev": 0.15, "min_proba": 0.10, "min_cote": 3.0, "max_cote": 99.0, "max_bets_per_day": 2},
        "staking": "fixed", "staking_params": {"amount": 1.0},
    },

    # === TARGET PLACE (top 3) ===
    {
        "name": "place_ev5_flat1",
        "target": "target_place",
        "algos": ["lightgbm"],
        "strategy": "ev",
        "strategy_params": {"min_ev": 0.05, "min_proba": 0.15, "min_cote": 2.0, "max_cote": 15.0, "max_bets_per_day": 5, "place_mode": True},
        "staking": "fixed", "staking_params": {"amount": 1.0},
        "place_mode": True,
    },
    {
        "name": "place_ev10_3pd",
        "target": "target_place",
        "algos": ["lightgbm"],
        "strategy": "ev",
        "strategy_params": {"min_ev": 0.10, "min_proba": 0.20, "min_cote": 2.0, "max_cote": 10.0, "max_bets_per_day": 3, "place_mode": True},
        "staking": "fixed", "staking_params": {"amount": 1.0},
        "place_mode": True,
    },
    {
        "name": "place_ens_ev5",
        "target": "target_place",
        "algos": ["lightgbm", "xgboost", "catboost"],
        "strategy": "ev",
        "strategy_params": {"min_ev": 0.05, "min_proba": 0.15, "min_cote": 2.0, "max_cote": 15.0, "max_bets_per_day": 5, "place_mode": True},
        "staking": "fixed", "staking_params": {"amount": 1.0},
        "place_mode": True,
    },
    {
        "name": "place_ens_ev10",
        "target": "target_place",
        "algos": ["lightgbm", "xgboost", "catboost"],
        "strategy": "ev",
        "strategy_params": {"min_ev": 0.10, "min_proba": 0.20, "min_cote": 2.0, "max_cote": 10.0, "max_bets_per_day": 3, "place_mode": True},
        "staking": "fixed", "staking_params": {"amount": 1.0},
        "place_mode": True,
    },
    {
        "name": "place_ev20_2pd",
        "target": "target_place",
        "algos": ["lightgbm"],
        "strategy": "ev",
        "strategy_params": {"min_ev": 0.20, "min_proba": 0.25, "min_cote": 2.0, "max_cote": 8.0, "max_bets_per_day": 2, "place_mode": True},
        "staking": "fixed", "staking_params": {"amount": 1.0},
        "place_mode": True,
    },

    # === KELLY STAKING ===
    {
        "name": "place_ens_ev10_K3",
        "target": "target_place",
        "algos": ["lightgbm", "xgboost", "catboost"],
        "strategy": "ev",
        "strategy_params": {"min_ev": 0.10, "min_proba": 0.20, "min_cote": 2.0, "max_cote": 10.0, "max_bets_per_day": 3, "place_mode": True},
        "staking": "kelly", "staking_params": {"fraction": 0.25, "max_bet_pct": 0.03},
        "place_mode": True,
    },
    {
        "name": "place_ens_ev10_K5",
        "target": "target_place",
        "algos": ["lightgbm", "xgboost", "catboost"],
        "strategy": "ev",
        "strategy_params": {"min_ev": 0.10, "min_proba": 0.20, "min_cote": 2.0, "max_cote": 10.0, "max_bets_per_day": 3, "place_mode": True},
        "staking": "kelly", "staking_params": {"fraction": 0.25, "max_bet_pct": 0.05},
        "place_mode": True,
    },
    {
        "name": "win_ens_ev5_K3",
        "target": "target_win",
        "algos": ["lightgbm", "xgboost", "catboost"],
        "strategy": "ev",
        "strategy_params": {"min_ev": 0.05, "min_proba": 0.08, "min_cote": 3.0, "max_cote": 99.0, "max_bets_per_day": 5},
        "staking": "kelly", "staking_params": {"fraction": 0.25, "max_bet_pct": 0.03},
    },
    {
        "name": "win_ens_ev5_K5",
        "target": "target_win",
        "algos": ["lightgbm", "xgboost", "catboost"],
        "strategy": "ev",
        "strategy_params": {"min_ev": 0.05, "min_proba": 0.08, "min_cote": 3.0, "max_cote": 99.0, "max_bets_per_day": 5},
        "staking": "kelly", "staking_params": {"fraction": 0.25, "max_bet_pct": 0.05},
    },
]


def main():
    t0 = time.time()

    # ── Étape 1 : Construire le dataset ──
    logger.info("Étape 1/4 — Construction du dataset…")
    df = build_training_set()
    gc.collect()  # Libérer la mémoire des workers

    # Forcer les targets en float (les None créent un dtype object)
    for col in ["target_win", "target_place"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    logger.info(f"Dataset : {len(df)} lignes, {df['id_date'].nunique()} jours")

    feature_cols = get_feature_columns(df)
    logger.info(f"Features : {len(feature_cols)} colonnes")

    new_feats = [c for c in feature_cols if c.startswith("r_gains") or c in ("r_type_piste", "r_nb_victoires_carriere", "r_nb_places_carriere", "r_nb_places_2", "r_nb_places_3", "r_jument_pleine")]
    logger.info(f"Nouvelles features détectées : {new_feats}")

    t1 = time.time()
    logger.info(f"  → Dataset construit en {t1 - t0:.0f}s")

    # ── Étape 2 : Pré-calculer les folds (une seule fois) ──
    logger.info("Étape 2/4 — Pré-calcul des folds walk-forward…")
    folds = compute_folds(df, train_months=12, test_months=3, step_months=3)
    logger.info(f"  {len(folds)} folds calculés")

    # ── Étape 3 : Identifier et entraîner tous les modèles nécessaires ──
    logger.info("Étape 3/4 — Entraînement des modèles (avec cache + parallélisation)…")

    # Identifier tous les (target, algo) nécessaires
    needed_combos = set()
    for cfg in CONFIGS:
        for algo in cfg["algos"]:
            needed_combos.add((cfg["target"], algo))

    logger.info(f"  {len(needed_combos)} combinaisons (target, algo) uniques à entraîner par fold")
    logger.info(f"  Total modèles à entraîner : {len(needed_combos)} × {len(folds)} folds = {len(needed_combos) * len(folds)}")
    logger.info(f"  (sans cache, ce serait {sum(len(c['algos']) for c in CONFIGS)} × {len(folds)} = {sum(len(c['algos']) for c in CONFIGS) * len(folds)} entraînements)")

    proba_cache = {}  # (fold_num, target, algo) → probas array (léger!)

    for fold in folds:
        t_fold = time.time()
        train_and_predict_for_fold(df, fold, feature_cols, needed_combos, proba_cache)
        gc.collect()
        logger.info(f"  Fold {fold['fold_num']} terminé en {time.time() - t_fold:.0f}s — cache: {len(proba_cache)} probas")

    t2 = time.time()
    logger.info(f"  → Tous les modèles entraînés en {t2 - t1:.0f}s")

    # ── Étape 4 : Évaluer toutes les configs (rapide, juste lookup + simulation) ──
    logger.info("Étape 4/4 — Évaluation des configurations…")

    results = []

    for i, cfg in enumerate(CONFIGS, 1):
        name = cfg["name"]
        target = cfg["target"]
        algos = cfg["algos"]
        place_mode = cfg.get("place_mode", False)
        strategy = cfg["strategy"]
        strategy_params = cfg["strategy_params"]
        staking_method = cfg["staking"]
        staking_params = cfg["staking_params"]
        initial_bankroll = 50.0

        logger.info(f"  [{i}/{len(CONFIGS)}] {name} (target={target}, algos={algos})")

        all_fold_results = []
        fold_metrics = []
        bankroll = initial_bankroll

        for fold in folds:
            # Récupérer les probas depuis le cache
            avg_proba = get_probas_for_config(fold, target, algos, proba_cache)
            if avg_proba is None:
                continue

            df_test = df[(df["id_date"] >= fold["train_end"]) & (df["id_date"] <= fold["test_end"])].copy()
            df_test["pred_proba"] = avg_proba

            # Appliquer la stratégie
            strategy_fn = STRATEGIES.get(strategy, STRATEGIES["ev"])
            bets = strategy_fn(df_test, **strategy_params)

            if bets.empty:
                continue

            # En mode placé : utiliser le rapport placé réel et la target place
            if place_mode:
                bets = bets.copy()
                # Utiliser le rapport PMU réel si disponible, sinon cote/3
                if "rapport_place" in bets.columns:
                    bets["m_cote"] = bets["rapport_place"].where(
                        bets["rapport_place"] > 0, bets["m_cote"] / 3.0
                    )
                else:
                    bets["m_cote"] = bets["m_cote"] / 3.0
                bets["target_win"] = bets["target_place"]

            # Simuler
            fold_results = _simulate_bets(bets, staking_method, staking_params, bankroll)

            if not fold_results.empty:
                bankroll = fold_results["bankroll"].iloc[-1]
                fold_m = compute_backtest_metrics(fold_results, bankroll)
                fold_m["fold"] = fold["fold_num"]
                fold_metrics.append(fold_m)
                all_fold_results.append(fold_results)

        # Agrégation
        if all_fold_results:
            all_results_df = pd.concat(all_fold_results, ignore_index=True)
            m = compute_backtest_metrics(all_results_df, initial_bankroll)
        else:
            m = compute_backtest_metrics(pd.DataFrame(), initial_bankroll)

        rois = [f["roi"] for f in fold_metrics] if fold_metrics else []
        folds_pos = sum(1 for r in rois if r > 0)
        folds_total = len(rois)

        results.append({
            "name": name,
            "target": target,
            "algos": "+".join(algos),
            "nb_bets": m["nb_bets"],
            "win_rate": m["win_rate"],
            "roi": m["roi"],
            "profit": m["total_profit"],
            "final_bankroll": m["final_bankroll"],
            "max_dd": m["max_drawdown_pct"],
            "sharpe": m["sharpe_ratio"],
            "avg_odds": m["avg_odds"],
            "folds_pos": folds_pos,
            "folds_total": folds_total,
        })
        logger.info(
            f"    → {m['nb_bets']} paris, ROI {m['roi']:+.1f}%, "
            f"DD {m['max_drawdown_pct']:.0f}%, "
            f"folds {folds_pos}/{folds_total}, "
            f"Sharpe {m['sharpe_ratio']:.4f}"
        )

    t3 = time.time()
    logger.info(f"  → Évaluation terminée en {t3 - t2:.0f}s")

    # ── Tableau final ──
    print("\n" + "=" * 120)
    print("  BACKTEST v3 — Résultats (nouvelles features + ensemble + placé + sélectivité)")
    print("=" * 120)
    print(
        f"  {'Config':<22s} {'Target':<7s} {'Algos':<12s} {'Paris':>6s} {'Win%':>6s} "
        f"{'ROI%':>8s} {'Profit':>8s} {'Bank':>6s} {'MaxDD':>7s} {'Sharpe':>7s} "
        f"{'CoteMoy':>8s} {'Folds+':>7s}"
    )
    print("-" * 120)

    for r in sorted(results, key=lambda x: x.get("roi", -999), reverse=True):
        if "error" in r:
            print(f"  {r['name']:<22s}  ERREUR: {r['error'][:60]}")
            continue
        folds_total = r['folds_total']
        ovf = "FAIBLE" if folds_total > 0 and r['folds_pos'] >= folds_total * 0.7 else (
            "MOYEN" if folds_total > 0 and r['folds_pos'] >= folds_total * 0.5 else "ELEVE"
        )
        print(
            f"  {r['name']:<22s} {r['target']:<7s} {r['algos']:<12s} "
            f"{r['nb_bets']:>6d} {r['win_rate']:>5.1f}% {r['roi']:>+7.1f}% "
            f"{r['profit']:>+7.0f}€ {r['final_bankroll']:>5.0f}€ {r['max_dd']:>6.1f}% "
            f"{r['sharpe']:>7.4f} {r['avg_odds']:>7.1f} "
            f"{r['folds_pos']:>2d}/{r['folds_total']:<2d} {ovf}"
        )

    print("=" * 120)

    # Best
    valid = [r for r in results if "error" not in r and r["nb_bets"] >= 10]
    if valid:
        best_roi = max(valid, key=lambda x: x["roi"])
        best_sharpe = max(valid, key=lambda x: x["sharpe"])
        print(f"\n  Meilleur ROI    : {best_roi['name']} → ROI {best_roi['roi']:+.1f}%, Sharpe {best_roi['sharpe']:.4f}, DD {best_roi['max_dd']:.0f}%")
        print(f"  Meilleur Sharpe : {best_sharpe['name']} → ROI {best_sharpe['roi']:+.1f}%, Sharpe {best_sharpe['sharpe']:.4f}, DD {best_sharpe['max_dd']:.0f}%")

    total_time = time.time() - t0
    print(f"\n  Temps total : {total_time:.0f}s ({total_time / 60:.1f} min)")


if __name__ == "__main__":
    main()
