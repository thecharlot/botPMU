"""
Optimisation des paramètres de la stratégie win_ensemble_ev.

Réutilise le même pipeline que backtest_v3.py :
- Construit le dataset une seule fois
- Entraîne les modèles une seule fois (cache des probas)
- Teste une grille de paramètres de stratégie sur les probas cachées

Cela permet de tester 100+ configurations en quelques secondes.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import gc
import logging
import time
from itertools import product

import numpy as np
import pandas as pd
from dateutil.relativedelta import relativedelta

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("optimize")

from src.features.builder import build_training_set, get_feature_columns
from src.model.trainer import train_model
from src.strategy.backtest import _simulate_bets, compute_backtest_metrics
from src.strategy.value_betting import strategy_ev


# ── Réutilisation du code de backtest_v3.py ──

def compute_folds(df, train_months=12, test_months=3, step_months=3):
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
            folds.append({"fold_num": fold_num, "train_end": train_end, "test_end": test_end})
        current_start = current_start + relativedelta(months=step_months)
    return folds


def train_and_cache_probas(df, folds, feature_cols, algos):
    """Entraîne tous les modèles et cache les probas."""
    proba_cache = {}
    target = "target_win"
    for fold in folds:
        fold_num = fold["fold_num"]
        train_end = fold["train_end"]
        test_end = fold["test_end"]
        df_test = df[(df["id_date"] >= train_end) & (df["id_date"] <= test_end)]
        X_test = df_test[feature_cols].values
        df_scope = df[df["id_date"] <= test_end]

        for algo in algos:
            if (fold_num, algo) in proba_cache:
                continue
            try:
                result = train_model(df_scope, target=target, algorithm=algo,
                                     train_end=train_end, val_end=test_end)
                model = result["model"]
                raw_proba = model.predict_proba(X_test)[:, 1]
                calibrator = result["metrics"].get("calibrator")
                cal_method = result["metrics"].get("cal_method", "isotonic")
                if calibrator is not None:
                    if cal_method == "isotonic":
                        proba = calibrator.predict(raw_proba)
                    else:
                        proba = calibrator.predict_proba(raw_proba.reshape(-1, 1))[:, 1]
                else:
                    proba = raw_proba
                proba_cache[(fold_num, algo)] = proba
                logger.info(f"  Fold {fold_num} {algo}: OK")
                del model, result
            except Exception as e:
                logger.warning(f"  Fold {fold_num} {algo}: ERREUR {e}")
            gc.collect()
    return proba_cache


def evaluate_config(df, folds, feature_cols, proba_cache, algos, params, initial_bankroll=50.0):
    """Évalue une configuration de paramètres sur tous les folds."""
    all_fold_results = []
    fold_metrics = []
    bankroll = initial_bankroll

    for fold in folds:
        fold_num = fold["fold_num"]
        train_end = fold["train_end"]
        test_end = fold["test_end"]

        # Moyenne des probas (ensemble)
        probas = []
        for algo in algos:
            p = proba_cache.get((fold_num, algo))
            if p is not None:
                probas.append(p)
        if not probas:
            continue
        avg_proba = np.mean(probas, axis=0)

        df_test = df[(df["id_date"] >= train_end) & (df["id_date"] <= test_end)].copy()
        df_test["pred_proba"] = avg_proba

        # Filtre discipline si spécifié
        if "disciplines" in params and params["disciplines"] is not None:
            df_test = df_test[df_test["r_discipline"].isin(params["disciplines"])]

        # Filtre nb partants si spécifié
        if "min_partants" in params:
            df_test = df_test[df_test["r_nb_partants"] >= params["min_partants"]]
        if "max_partants" in params:
            df_test = df_test[df_test["r_nb_partants"] <= params["max_partants"]]

        # Appliquer la stratégie EV
        bets = strategy_ev(
            df_test,
            min_ev=params.get("min_ev", 0.05),
            min_proba=params.get("min_proba", 0.08),
            min_cote=params.get("min_cote", 3.0),
            max_cote=params.get("max_cote", 99.0),
            max_bets_per_day=params.get("max_bets_per_day", 5),
        )

        if bets.empty:
            continue

        fold_results = _simulate_bets(bets, "fixed", {"amount": 1.0}, bankroll)
        if not fold_results.empty:
            bankroll = fold_results["bankroll"].iloc[-1]
            fold_m = compute_backtest_metrics(fold_results, bankroll)
            fold_m["fold"] = fold_num
            fold_metrics.append(fold_m)
            all_fold_results.append(fold_results)

    if all_fold_results:
        all_results = pd.concat(all_fold_results, ignore_index=True)
        m = compute_backtest_metrics(all_results, initial_bankroll)
    else:
        m = compute_backtest_metrics(pd.DataFrame(), initial_bankroll)

    rois = [f["roi"] for f in fold_metrics] if fold_metrics else []
    folds_pos = sum(1 for r in rois if r > 0)
    folds_total = len(rois)

    return {
        "nb_bets": m["nb_bets"],
        "win_rate": m["win_rate"],
        "roi": m["roi"],
        "profit": m["total_profit"],
        "max_dd": m.get("max_drawdown_pct", 0),
        "sharpe": m["sharpe_ratio"],
        "avg_odds": m["avg_odds"],
        "folds_pos": folds_pos,
        "folds_total": folds_total,
        "avg_bets_day": m.get("avg_bets_per_day", 0),
    }


def main():
    t0 = time.time()

    # ── Dataset ──
    logger.info("Construction du dataset...")
    df = build_training_set()
    gc.collect()
    feature_cols = get_feature_columns(df)
    logger.info(f"Dataset: {len(df)} lignes, {len(feature_cols)} features")

    # ── Folds ──
    folds = compute_folds(df)
    logger.info(f"{len(folds)} folds")

    # ── Entraîner les 3 modèles ensemble ──
    algos = ["lightgbm", "xgboost", "catboost"]
    logger.info("Entraînement des modèles (cache probas)...")
    proba_cache = train_and_cache_probas(df, folds, feature_cols, algos)
    logger.info(f"Cache: {len(proba_cache)} probas")

    t_train = time.time()
    logger.info(f"Entraînement terminé en {t_train - t0:.0f}s")

    # ── Grille de paramètres ──
    param_grid = {
        "min_ev": [0.03, 0.05, 0.08, 0.10, 0.15, 0.20],
        "min_proba": [0.06, 0.08, 0.10, 0.12],
        "min_cote": [2.5, 3.0, 4.0, 5.0],
        "max_cote": [12.0, 15.0, 20.0, 30.0, 99.0],
        "max_bets_per_day": [2, 3, 5],
    }

    # Générer toutes les combinaisons
    keys = list(param_grid.keys())
    values = list(param_grid.values())
    all_combos = list(product(*values))
    logger.info(f"\nGrille: {len(all_combos)} combinaisons à tester")

    # ── Évaluer chaque combinaison ──
    results = []
    for i, combo in enumerate(all_combos):
        params = dict(zip(keys, combo))
        r = evaluate_config(df, folds, feature_cols, proba_cache, algos, params)
        r["params"] = params
        results.append(r)
        if (i + 1) % 100 == 0:
            logger.info(f"  {i + 1}/{len(all_combos)} testés...")

    t_eval = time.time()
    logger.info(f"Évaluation terminée en {t_eval - t_train:.0f}s")

    # ── Filtrer : au moins 100 paris et 6/9 folds positifs ──
    valid = [r for r in results if r["nb_bets"] >= 100 and r["folds_pos"] >= 6]

    # ── Trier par Sharpe (meilleur indicateur risque/rendement) ──
    valid.sort(key=lambda x: x["sharpe"], reverse=True)

    # ── Affichage ──
    print("\n" + "=" * 140)
    print("  OPTIMISATION — Top 30 configurations (triées par Sharpe)")
    print("=" * 140)
    print(
        f"  {'#':>3s} {'min_ev':>7s} {'min_p':>6s} {'min_c':>6s} {'max_c':>6s} {'bpd':>4s} "
        f"{'Paris':>6s} {'Win%':>6s} {'ROI%':>8s} {'Profit':>8s} {'MaxDD':>7s} "
        f"{'Sharpe':>8s} {'CoteM':>6s} {'Folds+':>7s} {'B/J':>5s}"
    )
    print("-" * 140)

    for i, r in enumerate(valid[:30], 1):
        p = r["params"]
        ft = r["folds_total"]
        print(
            f"  {i:>3d} {p['min_ev']:>7.2f} {p['min_proba']:>6.2f} {p['min_cote']:>6.1f} "
            f"{p['max_cote']:>6.1f} {p['max_bets_per_day']:>4d} "
            f"{r['nb_bets']:>6d} {r['win_rate']:>5.1f}% {r['roi']:>+7.1f}% "
            f"{r['profit']:>+7.0f}€ {r['max_dd']:>6.1f}% "
            f"{r['sharpe']:>8.4f} {r['avg_odds']:>5.1f} "
            f"{r['folds_pos']:>2d}/{ft:<2d} {r['avg_bets_day']:>4.1f}"
        )

    print("=" * 140)

    # ── Aussi trier par ROI pour comparaison ──
    valid_roi = sorted(valid, key=lambda x: x["roi"], reverse=True)
    print("\n  Top 10 par ROI (pour comparaison) :")
    print("-" * 140)
    for i, r in enumerate(valid_roi[:10], 1):
        p = r["params"]
        ft = r["folds_total"]
        print(
            f"  {i:>3d} {p['min_ev']:>7.2f} {p['min_proba']:>6.2f} {p['min_cote']:>6.1f} "
            f"{p['max_cote']:>6.1f} {p['max_bets_per_day']:>4d} "
            f"{r['nb_bets']:>6d} {r['win_rate']:>5.1f}% {r['roi']:>+7.1f}% "
            f"{r['profit']:>+7.0f}€ {r['max_dd']:>6.1f}% "
            f"{r['sharpe']:>8.4f} {r['avg_odds']:>5.1f} "
            f"{r['folds_pos']:>2d}/{ft:<2d} {r['avg_bets_day']:>4.1f}"
        )

    # ── Baseline (config actuelle) ──
    baseline = [r for r in results if
                r["params"]["min_ev"] == 0.05 and
                r["params"]["min_proba"] == 0.08 and
                r["params"]["min_cote"] == 3.0 and
                r["params"]["max_cote"] == 99.0 and
                r["params"]["max_bets_per_day"] == 5]
    if baseline:
        b = baseline[0]
        p = b["params"]
        print(f"\n  BASELINE (config actuelle) :")
        print(
            f"  --- {p['min_ev']:>7.2f} {p['min_proba']:>6.2f} {p['min_cote']:>6.1f} "
            f"{p['max_cote']:>6.1f} {p['max_bets_per_day']:>4d} "
            f"{b['nb_bets']:>6d} {b['win_rate']:>5.1f}% {b['roi']:>+7.1f}% "
            f"{b['profit']:>+7.0f}€ {b['max_dd']:>6.1f}% "
            f"{b['sharpe']:>8.4f} {b['avg_odds']:>5.1f} "
            f"{b['folds_pos']:>2d}/{b['folds_total']:<2d} {b['avg_bets_day']:>4.1f}"
        )

    # ── Test avec filtre discipline (PLAT seulement) ──
    print("\n\n  === TEST FILTRE DISCIPLINE ===")
    discipline_configs = [
        ("PLAT seul", {"disciplines": [0]}),
        ("ATTELE seul", {"disciplines": [1]}),
        ("PLAT+ATTELE", {"disciplines": [0, 1]}),
        ("PLAT+ATTELE+MONTE", {"disciplines": [0, 1, 2]}),
        ("Toutes (baseline)", {"disciplines": None}),
    ]

    # Utiliser les meilleurs params trouvés (top 1 Sharpe)
    if valid:
        best_params = valid[0]["params"].copy()
    else:
        best_params = {"min_ev": 0.05, "min_proba": 0.08, "min_cote": 3.0, "max_cote": 99.0, "max_bets_per_day": 5}

    print(f"  Params utilisés: {best_params}")
    print(
        f"  {'Config':<25s} {'Paris':>6s} {'Win%':>6s} {'ROI%':>8s} {'Profit':>8s} "
        f"{'MaxDD':>7s} {'Sharpe':>8s} {'Folds+':>7s}"
    )
    print("-" * 90)

    for name, disc_params in discipline_configs:
        test_params = {**best_params, **disc_params}
        r = evaluate_config(df, folds, feature_cols, proba_cache, algos, test_params)
        print(
            f"  {name:<25s} {r['nb_bets']:>6d} {r['win_rate']:>5.1f}% {r['roi']:>+7.1f}% "
            f"{r['profit']:>+7.0f}€ {r['max_dd']:>6.1f}% "
            f"{r['sharpe']:>8.4f} {r['folds_pos']:>2d}/{r['folds_total']:<2d}"
        )

    # ── Test filtre nb partants ──
    print("\n\n  === TEST FILTRE NB PARTANTS ===")
    partants_configs = [
        ("8-16 partants", {"min_partants": 8, "max_partants": 16}),
        ("8-20 partants", {"min_partants": 8, "max_partants": 20}),
        ("10-16 partants", {"min_partants": 10, "max_partants": 16}),
        ("Tous (baseline)", {}),
    ]

    print(f"  Params utilisés: {best_params}")
    print(
        f"  {'Config':<25s} {'Paris':>6s} {'Win%':>6s} {'ROI%':>8s} {'Profit':>8s} "
        f"{'MaxDD':>7s} {'Sharpe':>8s} {'Folds+':>7s}"
    )
    print("-" * 90)

    for name, part_params in partants_configs:
        test_params = {**best_params, **part_params}
        r = evaluate_config(df, folds, feature_cols, proba_cache, algos, test_params)
        print(
            f"  {name:<25s} {r['nb_bets']:>6d} {r['win_rate']:>5.1f}% {r['roi']:>+7.1f}% "
            f"{r['profit']:>+7.0f}€ {r['max_dd']:>6.1f}% "
            f"{r['sharpe']:>8.4f} {r['folds_pos']:>2d}/{r['folds_total']:<2d}"
        )

    total = time.time() - t0
    print(f"\n  Temps total: {total:.0f}s ({total / 60:.1f} min)")


if __name__ == "__main__":
    main()
