"""
Backtest grid search — teste plusieurs combinaisons de stratégies/paramètres.

Construit le dataset UNE SEULE FOIS puis boucle sur les configs.
Usage :
    python scripts/backtest_grid.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import logging
logging.basicConfig(level=logging.WARNING)  # silencieux sauf erreurs
logger = logging.getLogger("grid")
logger.setLevel(logging.INFO)

from src.features.builder import build_training_set
from src.strategy.backtest import backtest_walkforward, compute_backtest_metrics

# ── Configurations à tester ──────────────────────────────────
CONFIGS = [
    # Stratégie confidence_cote avec différents seuils
    {
        "name": "conf15_cote3",
        "strategy": "confidence_cote",
        "strategy_params": {"min_confidence": 0.15, "min_cote": 3.0, "max_bets_per_day": 5},
    },
    {
        "name": "conf15_cote4",
        "strategy": "confidence_cote",
        "strategy_params": {"min_confidence": 0.15, "min_cote": 4.0, "max_bets_per_day": 5},
    },
    {
        "name": "conf15_cote5",
        "strategy": "confidence_cote",
        "strategy_params": {"min_confidence": 0.15, "min_cote": 5.0, "max_bets_per_day": 5},
    },
    {
        "name": "conf20_cote3",
        "strategy": "confidence_cote",
        "strategy_params": {"min_confidence": 0.20, "min_cote": 3.0, "max_bets_per_day": 5},
    },
    {
        "name": "conf20_cote4",
        "strategy": "confidence_cote",
        "strategy_params": {"min_confidence": 0.20, "min_cote": 4.0, "max_bets_per_day": 5},
    },
    {
        "name": "conf20_cote5",
        "strategy": "confidence_cote",
        "strategy_params": {"min_confidence": 0.20, "min_cote": 5.0, "max_bets_per_day": 5},
    },
    {
        "name": "conf10_cote3",
        "strategy": "confidence_cote",
        "strategy_params": {"min_confidence": 0.10, "min_cote": 3.0, "max_bets_per_day": 5},
    },
    {
        "name": "conf10_cote5",
        "strategy": "confidence_cote",
        "strategy_params": {"min_confidence": 0.10, "min_cote": 5.0, "max_bets_per_day": 5},
    },
    # Value betting avec différentes marges
    {
        "name": "value_15pct",
        "strategy": "value_betting",
        "strategy_params": {"margin": 0.15},
    },
    {
        "name": "value_30pct",
        "strategy": "value_betting",
        "strategy_params": {"margin": 0.30},
    },
    # Référence : top_confidence (déjà testé, pour comparer)
    {
        "name": "top_conf25",
        "strategy": "top_confidence",
        "strategy_params": {"min_confidence": 0.25, "max_bets_per_day": 5},
    },
]

COMMON = {
    "algorithm": "lightgbm",
    "staking_method": "kelly",
    "staking_params": {"fraction": 0.25},
    "initial_bankroll": 50.0,
    "train_months": 12,
    "test_months": 3,
    "step_months": 3,
}


def main():
    logger.info("Construction du dataset (une seule fois)…")
    df = build_training_set()
    logger.info(f"Dataset : {len(df)} lignes, {df['id_date'].nunique()} jours\n")

    results = []

    for i, cfg in enumerate(CONFIGS, 1):
        name = cfg["name"]
        logger.info(f"[{i}/{len(CONFIGS)}] Backtest : {name}")

        try:
            bt = backtest_walkforward(
                df=df,
                strategy=cfg["strategy"],
                strategy_params=cfg["strategy_params"],
                **COMMON,
            )
            m = bt["global_metrics"]
            results.append({
                "name": name,
                "strategy": cfg["strategy"],
                "params": cfg["strategy_params"],
                "nb_bets": m["nb_bets"],
                "win_rate": m["win_rate"],
                "roi": m["roi"],
                "profit": m["total_profit"],
                "final_bankroll": m["final_bankroll"],
                "max_dd": m["max_drawdown_pct"],
                "sharpe": m["sharpe_ratio"],
                "avg_odds": m["avg_odds"],
                "folds_pos": bt["folds_positifs"],
                "folds_total": bt["folds_total"],
                "overfitting": bt["overfitting_risk"],
            })
            logger.info(
                f"  → {m['nb_bets']} paris, ROI {m['roi']:+.1f}%, "
                f"bankroll {m['final_bankroll']:.0f}€, "
                f"folds {bt['folds_positifs']}/{bt['folds_total']}"
            )
        except Exception as e:
            logger.error(f"  Erreur : {e}")
            results.append({"name": name, "error": str(e)})

    # ── Tableau récapitulatif ──
    print("\n" + "=" * 100)
    print("  GRID SEARCH — Résultats comparatifs")
    print("=" * 100)
    print(
        f"  {'Config':<18s} {'Paris':>6s} {'Win%':>6s} {'ROI%':>8s} "
        f"{'Profit':>8s} {'Bankroll':>9s} {'MaxDD':>7s} {'Sharpe':>7s} "
        f"{'CoteMoy':>8s} {'Folds+':>7s} {'Overfit':>8s}"
    )
    print("-" * 100)

    for r in sorted(results, key=lambda x: x.get("roi", -999), reverse=True):
        if "error" in r:
            print(f"  {r['name']:<18s}  ERREUR: {r['error']}")
            continue
        print(
            f"  {r['name']:<18s} {r['nb_bets']:>6d} {r['win_rate']:>5.1f}% "
            f"{r['roi']:>+7.1f}% {r['profit']:>+7.0f}€ {r['final_bankroll']:>8.0f}€ "
            f"{r['max_dd']:>6.1f}% {r['sharpe']:>7.4f} {r['avg_odds']:>7.1f} "
            f"{r['folds_pos']:>2d}/{r['folds_total']:<2d}  {r['overfitting']:>8s}"
        )

    print("=" * 100)

    # Meilleure config
    valid = [r for r in results if "error" not in r and r["nb_bets"] >= 10]
    if valid:
        best = max(valid, key=lambda x: x["roi"])
        print(f"\n  Meilleure config : {best['name']}")
        print(f"  ROI: {best['roi']:+.1f}% | Profit: {best['profit']:+.0f}€ | Sharpe: {best['sharpe']:.4f}")
        print(f"  Paramètres : {best['params']}")


if __name__ == "__main__":
    main()
