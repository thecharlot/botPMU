"""
Moteur de backtest — simule les paris sur des données historiques.

Deux modes :
1. backtest_simple()  : entraîne une fois, teste sur la fin
2. backtest_walkforward() : ré-entraîne le modèle régulièrement (anti-overfitting)

Le walk-forward est le test le plus fiable : il simule ce qui se serait
RÉELLEMENT passé si on avait utilisé le bot dans le passé.
"""

import logging
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from src.features.builder import build_training_set, get_feature_columns
from src.model.trainer import train_model
from src.strategy.kelly import STAKING_METHODS
from src.strategy.value_betting import STRATEGIES

logger = logging.getLogger(__name__)


def _simulate_bets(
    bets_df: pd.DataFrame,
    staking_method: str = "fixed",
    staking_params: dict | None = None,
    initial_bankroll: float = 1000.0,
) -> pd.DataFrame:
    """
    Simule les paris sur un DataFrame de bets sélectionnés.

    Ajoute les colonnes : stake, gain, profit, bankroll.
    """
    if staking_params is None:
        staking_params = {}

    staker = STAKING_METHODS.get(staking_method, STAKING_METHODS["fixed"])
    bankroll = initial_bankroll
    results = []

    for _, row in bets_df.iterrows():
        cote = row.get("m_cote", 0)
        pred_proba = row.get("pred_proba", 0)
        is_win = row.get("target_win", 0) == 1

        # Calculer la mise
        stake = staker(
            bankroll=bankroll,
            pred_proba=pred_proba,
            cote=cote,
            **staking_params,
        )

        if stake <= 0 or stake > bankroll:
            continue

        # Résultat du pari
        if is_win:
            gain = stake * cote
            profit = gain - stake
        else:
            gain = 0
            profit = -stake

        bankroll += profit

        results.append({
            "date": row.get("id_date"),
            "reunion": row.get("id_reunion"),
            "course": row.get("id_course"),
            "cheval": row.get("id_cheval"),
            "num_pmu": row.get("id_num_pmu"),
            "cote": cote,
            "pred_proba": pred_proba,
            "target_win": row.get("target_win"),
            "stake": stake,
            "gain": gain,
            "profit": profit,
            "bankroll": bankroll,
        })

    return pd.DataFrame(results)


def compute_backtest_metrics(results_df: pd.DataFrame, initial_bankroll: float = 1000.0) -> dict:
    """
    Calcule toutes les métriques d'un backtest.
    """
    if results_df.empty:
        return {
            "nb_bets": 0, "nb_wins": 0, "win_rate": 0,
            "total_staked": 0, "total_profit": 0, "roi": 0,
            "final_bankroll": initial_bankroll,
            "max_drawdown_pct": 0, "max_losing_streak": 0,
            "sharpe_ratio": 0, "avg_odds": 0,
        }

    nb_bets = len(results_df)
    nb_wins = (results_df["profit"] > 0).sum()
    total_staked = results_df["stake"].sum()
    total_profit = results_df["profit"].sum()
    roi = (total_profit / total_staked * 100) if total_staked > 0 else 0

    # Max drawdown (pire baisse depuis un pic)
    bankroll_series = results_df["bankroll"].values
    peak = initial_bankroll
    max_dd = 0
    for b in bankroll_series:
        if b > peak:
            peak = b
        dd = (peak - b) / peak * 100
        if dd > max_dd:
            max_dd = dd

    # Plus longue série perdante
    streak = 0
    max_streak = 0
    for p in results_df["profit"].values:
        if p < 0:
            streak += 1
            max_streak = max(max_streak, streak)
        else:
            streak = 0

    # Sharpe ratio (adapté : rendement moyen / écart-type des rendements)
    returns = results_df["profit"] / results_df["stake"]
    sharpe = (returns.mean() / returns.std()) if returns.std() > 0 else 0

    # Par jour
    daily = results_df.groupby("date").agg(
        daily_profit=("profit", "sum"),
        daily_bets=("stake", "count"),
    )

    return {
        "nb_bets": nb_bets,
        "nb_wins": nb_wins,
        "win_rate": nb_wins / nb_bets * 100,
        "total_staked": round(total_staked, 2),
        "total_profit": round(total_profit, 2),
        "roi": round(roi, 2),
        "final_bankroll": round(bankroll_series[-1], 2),
        "max_drawdown_pct": round(max_dd, 2),
        "max_losing_streak": max_streak,
        "sharpe_ratio": round(sharpe, 4),
        "avg_odds": round(results_df["cote"].mean(), 2),
        "avg_stake": round(results_df["stake"].mean(), 2),
        "nb_days": len(daily),
        "avg_bets_per_day": round(nb_bets / max(len(daily), 1), 1),
    }


# ──────────────────────────────────────────────
# Backtest walk-forward (anti-overfitting)
# ──────────────────────────────────────────────

def backtest_walkforward(
    df: pd.DataFrame | None = None,
    algorithm: str = "lightgbm",
    target: str = "target_win",
    strategy: str = "value_betting",
    strategy_params: dict | None = None,
    staking_method: str = "kelly",
    staking_params: dict | None = None,
    initial_bankroll: float = 1000.0,
    train_months: int = 6,
    test_months: int = 2,
    step_months: int = 2,
) -> dict:
    """
    Backtest walk-forward : le test le plus fiable.

    Principe :
    1. Entraîner le modèle sur les N premiers mois
    2. Prédire et simuler les paris sur les M mois suivants
    3. Avancer de S mois et recommencer
    4. Agréger les résultats de tous les folds

    Si le ROI est positif sur TOUS les folds → stratégie robuste.
    Si positif sur 1 fold seulement → overfitting probable.
    """
    if strategy_params is None:
        strategy_params = {}
    if staking_params is None:
        staking_params = {}

    # Construire le dataset si nécessaire
    if df is None:
        logger.info("Construction du dataset…")
        df = build_training_set()

    if df.empty:
        return {"error": "Pas de données"}

    feature_cols = get_feature_columns(df)
    dates = sorted(df["id_date"].unique())
    min_date = dates[0]
    max_date = dates[-1]

    logger.info(f"Walk-forward backtest : {min_date} → {max_date}")
    logger.info(f"  Train: {train_months}m, Test: {test_months}m, Step: {step_months}m")
    logger.info(f"  Stratégie: {strategy}, Mise: {staking_method}, Algo: {algorithm}")

    all_fold_results = []
    fold_metrics = []
    bankroll = initial_bankroll
    fold_num = 0

    current_start = min_date

    while True:
        # Dates du fold
        train_end_dt = datetime.combine(current_start, datetime.min.time()) + timedelta(days=train_months * 30)
        train_end = train_end_dt.date()
        test_end_dt = train_end_dt + timedelta(days=test_months * 30)
        test_end = test_end_dt.date()

        if train_end >= max_date:
            break

        fold_num += 1
        logger.info(f"\n  === Fold {fold_num} : Train→{train_end}, Test {train_end}→{test_end} ===")

        # Split
        df_train = df[df["id_date"] < train_end]
        df_test = df[(df["id_date"] >= train_end) & (df["id_date"] <= test_end)]

        if len(df_train) < 100 or len(df_test) < 20:
            logger.info(f"  Fold {fold_num} ignoré : pas assez de données")
            current_start_dt = datetime.combine(current_start, datetime.min.time()) + timedelta(days=step_months * 30)
            current_start = current_start_dt.date()
            continue

        # Entraîner le modèle sur ce fold
        try:
            result = train_model(df, target=target, algorithm=algorithm, train_end=train_end)
        except Exception as e:
            logger.warning(f"  Erreur entraînement fold {fold_num}: {e}")
            current_start_dt = datetime.combine(current_start, datetime.min.time()) + timedelta(days=step_months * 30)
            current_start = current_start_dt.date()
            continue

        model = result["model"]

        # Prédire sur la période de test
        X_test = df_test[feature_cols].values
        df_test = df_test.copy()
        df_test["pred_proba"] = model.predict_proba(X_test)[:, 1]

        # Appliquer la stratégie
        strategy_fn = STRATEGIES.get(strategy, STRATEGIES["value_betting"])
        bets = strategy_fn(df_test, **strategy_params)

        if bets.empty:
            logger.info(f"  Fold {fold_num} : aucun pari sélectionné")
            current_start_dt = datetime.combine(current_start, datetime.min.time()) + timedelta(days=step_months * 30)
            current_start = current_start_dt.date()
            continue

        # Simuler les paris
        fold_results = _simulate_bets(
            bets,
            staking_method=staking_method,
            staking_params=staking_params,
            initial_bankroll=bankroll,
        )

        if not fold_results.empty:
            bankroll = fold_results["bankroll"].iloc[-1]
            fold_m = compute_backtest_metrics(fold_results, initial_bankroll=bankroll)
            fold_m["fold"] = fold_num
            fold_m["train_end"] = str(train_end)
            fold_m["test_end"] = str(test_end)
            fold_metrics.append(fold_m)
            all_fold_results.append(fold_results)

            logger.info(
                f"  Fold {fold_num} : {fold_m['nb_bets']} paris, "
                f"ROI {fold_m['roi']:+.1f}%, "
                f"bankroll {bankroll:.0f}€"
            )

        # Avancer
        current_start_dt = datetime.combine(current_start, datetime.min.time()) + timedelta(days=step_months * 30)
        current_start = current_start_dt.date()

    # Résultats agrégés
    if all_fold_results:
        all_results = pd.concat(all_fold_results, ignore_index=True)
        global_metrics = compute_backtest_metrics(all_results, initial_bankroll=initial_bankroll)
    else:
        all_results = pd.DataFrame()
        global_metrics = compute_backtest_metrics(pd.DataFrame(), initial_bankroll)

    # Analyse d'overfitting
    if fold_metrics:
        rois = [f["roi"] for f in fold_metrics]
        folds_positifs = sum(1 for r in rois if r > 0)
        folds_total = len(rois)
        overfitting_risk = "FAIBLE" if folds_positifs >= folds_total * 0.7 else (
            "MOYEN" if folds_positifs >= folds_total * 0.5 else "ÉLEVÉ"
        )
    else:
        overfitting_risk = "INCONNU"
        folds_positifs = 0
        folds_total = 0

    return {
        "global_metrics": global_metrics,
        "fold_metrics": fold_metrics,
        "all_results": all_results,
        "overfitting_risk": overfitting_risk,
        "folds_positifs": folds_positifs,
        "folds_total": folds_total,
        "config": {
            "algorithm": algorithm,
            "strategy": strategy,
            "staking_method": staking_method,
            "train_months": train_months,
            "test_months": test_months,
            "initial_bankroll": initial_bankroll,
        },
    }


def print_backtest_results(bt: dict):
    """Affiche les résultats du backtest de manière lisible."""
    m = bt["global_metrics"]
    config = bt["config"]

    print("=" * 70)
    print("  BACKTEST — Résultats")
    print("=" * 70)
    print(f"  Algo: {config['algorithm']} | Stratégie: {config['strategy']} | Mise: {config['staking_method']}")
    print(f"  Bankroll initiale: {config['initial_bankroll']}€")
    print()

    print(f"  --- Résultats globaux ---")
    print(f"  Nb paris          : {m['nb_bets']:>8d}")
    print(f"  Nb gagnants       : {m['nb_wins']:>8d}")
    print(f"  Taux de réussite  : {m['win_rate']:>7.1f}%")
    print(f"  Total misé        : {m['total_staked']:>8.0f}€")
    print(f"  Profit/Perte      : {m['total_profit']:>+8.0f}€")
    print(f"  ROI               : {m['roi']:>+7.1f}%")
    print(f"  Bankroll finale   : {m['final_bankroll']:>8.0f}€")
    print(f"  Max drawdown      : {m['max_drawdown_pct']:>7.1f}%")
    print(f"  Série perdante max: {m['max_losing_streak']:>8d}")
    print(f"  Sharpe ratio      : {m['sharpe_ratio']:>8.4f}")
    print(f"  Cote moyenne      : {m['avg_odds']:>8.1f}")
    print(f"  Mise moyenne      : {m['avg_stake']:>8.1f}€")
    print(f"  Jours de paris    : {m['nb_days']:>8d}")
    print(f"  Paris/jour moyen  : {m['avg_bets_per_day']:>8.1f}")

    # Résultats par fold
    if bt["fold_metrics"]:
        print(f"\n  --- Résultats par fold (walk-forward) ---")
        print(f"  {'Fold':>4s}  {'Période':>25s}  {'Paris':>6s}  {'Win%':>6s}  {'ROI%':>8s}  {'Bankroll':>10s}")
        for fm in bt["fold_metrics"]:
            periode = f"{fm['train_end']} → {fm['test_end']}"
            print(
                f"  {fm['fold']:>4d}  {periode:>25s}  {fm['nb_bets']:>6d}  "
                f"{fm['win_rate']:>5.1f}%  {fm['roi']:>+7.1f}%  "
                f"{fm['final_bankroll']:>9.0f}€"
            )

    # Verdict overfitting
    print(f"\n  --- Analyse overfitting ---")
    print(f"  Folds positifs    : {bt['folds_positifs']}/{bt['folds_total']}")
    risk = bt["overfitting_risk"]
    if risk == "FAIBLE":
        verdict = "Stratégie robuste — résultats cohérents sur toutes les périodes"
    elif risk == "MOYEN":
        verdict = "Résultats mitigés — la stratégie ne fonctionne pas dans toutes les conditions"
    else:
        verdict = "ATTENTION — résultats probablement dus à l'overfitting"
    print(f"  Risque overfitting: {risk}")
    print(f"  Verdict           : {verdict}")

    print("=" * 70)
