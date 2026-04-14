"""
Backtest grid search v2 — avec calibration, stratégie EV, staking conservateur.

Basé sur la littérature :
- Benter (1994) : calibration + fractional Kelly
- Wharton study (2023) : 1/10 Kelly + cap 2% + edge minimum 5%
- Betwise : ROI réaliste 0.5-1.5%, zone optimale cote 3-10
- NBER : favorite-longshot bias → éviter extrêmes

Usage :
    python scripts/backtest_grid_v2.py
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import logging
logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger("grid_v2")
logger.setLevel(logging.INFO)

from src.features.builder import build_training_set
from src.strategy.backtest import backtest_walkforward

# ── Configurations à tester ──────────────────────────────────

# Stratégie EV (la principale, issue de la recherche)
EV_CONFIGS = [
    # EV avec différents seuils d'edge et zones de cotes
    {
        "name": "ev5_c3-10",
        "strategy": "ev",
        "strategy_params": {"min_ev": 0.05, "min_proba": 0.08, "min_cote": 3.0, "max_cote": 10.0, "max_bets_per_day": 5},
    },
    {
        "name": "ev5_c3-8",
        "strategy": "ev",
        "strategy_params": {"min_ev": 0.05, "min_proba": 0.08, "min_cote": 3.0, "max_cote": 8.0, "max_bets_per_day": 5},
    },
    {
        "name": "ev10_c3-10",
        "strategy": "ev",
        "strategy_params": {"min_ev": 0.10, "min_proba": 0.08, "min_cote": 3.0, "max_cote": 10.0, "max_bets_per_day": 5},
    },
    {
        "name": "ev10_c3-8",
        "strategy": "ev",
        "strategy_params": {"min_ev": 0.10, "min_proba": 0.08, "min_cote": 3.0, "max_cote": 8.0, "max_bets_per_day": 5},
    },
    {
        "name": "ev15_c3-10",
        "strategy": "ev",
        "strategy_params": {"min_ev": 0.15, "min_proba": 0.08, "min_cote": 3.0, "max_cote": 10.0, "max_bets_per_day": 5},
    },
    {
        "name": "ev5_c4-12",
        "strategy": "ev",
        "strategy_params": {"min_ev": 0.05, "min_proba": 0.08, "min_cote": 4.0, "max_cote": 12.0, "max_bets_per_day": 5},
    },
    {
        "name": "ev10_c4-12",
        "strategy": "ev",
        "strategy_params": {"min_ev": 0.10, "min_proba": 0.08, "min_cote": 4.0, "max_cote": 12.0, "max_bets_per_day": 5},
    },
    # EV sans limite max de cote (pour comparer)
    {
        "name": "ev5_c3-99",
        "strategy": "ev",
        "strategy_params": {"min_ev": 0.05, "min_proba": 0.08, "min_cote": 3.0, "max_cote": 99.0, "max_bets_per_day": 5},
    },
]

# Les meilleures configs de la v1 pour référence
REF_CONFIGS = [
    {
        "name": "conf15_c5_ref",
        "strategy": "confidence_cote",
        "strategy_params": {"min_confidence": 0.15, "min_cote": 5.0, "max_bets_per_day": 5},
    },
    {
        "name": "conf10_c5_ref",
        "strategy": "confidence_cote",
        "strategy_params": {"min_confidence": 0.10, "min_cote": 5.0, "max_bets_per_day": 5},
    },
]

ALL_CONFIGS = EV_CONFIGS + REF_CONFIGS

# Staking methods à tester pour chaque stratégie gagnante
STAKING_VARIANTS = [
    {"name": "k10_cap2", "method": "kelly", "params": {"fraction": 0.10, "max_bet_pct": 0.02, "min_bet": 0.5}},
    {"name": "k15_cap3", "method": "kelly", "params": {"fraction": 0.15, "max_bet_pct": 0.03, "min_bet": 0.5}},
    {"name": "k25_cap2", "method": "kelly", "params": {"fraction": 0.25, "max_bet_pct": 0.02, "min_bet": 0.5}},
    {"name": "flat1", "method": "fixed", "params": {"amount": 1.0}},
    {"name": "prop1pct", "method": "proportional", "params": {"base_pct": 0.01, "max_bet_pct": 0.02, "min_bet": 0.5}},
]


def main():
    logger.info("Construction du dataset (une seule fois)…")
    df = build_training_set()
    logger.info(f"Dataset : {len(df)} lignes, {df['id_date'].nunique()} jours\n")

    # ── Phase 1 : Tester toutes les stratégies avec Kelly 1/10 + cap 2% ──
    logger.info("=" * 60)
    logger.info("PHASE 1 : Screening des stratégies (Kelly 1/10, cap 2%)")
    logger.info("=" * 60)

    base_staking = {"fraction": 0.10, "max_bet_pct": 0.02, "min_bet": 0.5}
    phase1_results = []

    for i, cfg in enumerate(ALL_CONFIGS, 1):
        name = cfg["name"]
        logger.info(f"[{i}/{len(ALL_CONFIGS)}] {name}")

        try:
            bt = backtest_walkforward(
                df=df,
                strategy=cfg["strategy"],
                strategy_params=cfg["strategy_params"],
                algorithm="lightgbm",
                staking_method="kelly",
                staking_params=base_staking,
                initial_bankroll=50.0,
                train_months=12,
                test_months=3,
                step_months=3,
            )
            m = bt["global_metrics"]
            phase1_results.append({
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
                f"DD {m['max_drawdown_pct']:.0f}%, "
                f"folds {bt['folds_positifs']}/{bt['folds_total']}"
            )
        except Exception as e:
            logger.error(f"  Erreur : {e}")
            phase1_results.append({"name": name, "error": str(e)})

    # Afficher résultats Phase 1
    print("\n" + "=" * 110)
    print("  PHASE 1 — Screening stratégies (Kelly 1/10, cap 2%, bankroll 50€)")
    print("=" * 110)
    print(
        f"  {'Config':<16s} {'Paris':>6s} {'Win%':>6s} {'ROI%':>8s} "
        f"{'Profit':>8s} {'Bank':>6s} {'MaxDD':>7s} {'Sharpe':>7s} "
        f"{'CoteMoy':>8s} {'Folds+':>7s} {'Overfit':>8s}"
    )
    print("-" * 110)

    for r in sorted(phase1_results, key=lambda x: x.get("roi", -999), reverse=True):
        if "error" in r:
            print(f"  {r['name']:<16s}  ERREUR: {r['error']}")
            continue
        print(
            f"  {r['name']:<16s} {r['nb_bets']:>6d} {r['win_rate']:>5.1f}% "
            f"{r['roi']:>+7.1f}% {r['profit']:>+7.0f}€ {r['final_bankroll']:>5.0f}€ "
            f"{r['max_dd']:>6.1f}% {r['sharpe']:>7.4f} {r['avg_odds']:>7.1f} "
            f"{r['folds_pos']:>2d}/{r['folds_total']:<2d}  {r['overfitting']:>8s}"
        )
    print("=" * 110)

    # ── Phase 2 : Top 3 stratégies × 5 stakings ──
    valid = [r for r in phase1_results if "error" not in r and r["nb_bets"] >= 10]
    top3 = sorted(valid, key=lambda x: x["roi"], reverse=True)[:3]

    if not top3:
        print("\nAucune stratégie viable trouvée.")
        return

    # Retrouver les configs des top 3
    top3_configs = []
    for t in top3:
        for cfg in ALL_CONFIGS:
            if cfg["name"] == t["name"]:
                top3_configs.append(cfg)
                break

    logger.info("\n" + "=" * 60)
    logger.info("PHASE 2 : Top 3 stratégies × 5 stakings")
    logger.info("=" * 60)

    phase2_results = []

    for cfg in top3_configs:
        for stk in STAKING_VARIANTS:
            combo_name = f"{cfg['name']}_{stk['name']}"
            logger.info(f"  {combo_name}")

            try:
                bt = backtest_walkforward(
                    df=df,
                    strategy=cfg["strategy"],
                    strategy_params=cfg["strategy_params"],
                    algorithm="lightgbm",
                    staking_method=stk["method"],
                    staking_params=stk["params"],
                    initial_bankroll=50.0,
                    train_months=12,
                    test_months=3,
                    step_months=3,
                )
                m = bt["global_metrics"]
                phase2_results.append({
                    "name": combo_name,
                    "strategy_name": cfg["name"],
                    "staking_name": stk["name"],
                    "nb_bets": m["nb_bets"],
                    "win_rate": m["win_rate"],
                    "roi": m["roi"],
                    "profit": m["total_profit"],
                    "final_bankroll": m["final_bankroll"],
                    "max_dd": m["max_drawdown_pct"],
                    "sharpe": m["sharpe_ratio"],
                    "avg_odds": m["avg_odds"],
                    "avg_stake": m["avg_stake"],
                    "folds_pos": bt["folds_positifs"],
                    "folds_total": bt["folds_total"],
                    "overfitting": bt["overfitting_risk"],
                })
                logger.info(
                    f"    → ROI {m['roi']:+.1f}%, DD {m['max_drawdown_pct']:.0f}%, "
                    f"Sharpe {m['sharpe_ratio']:.4f}"
                )
            except Exception as e:
                logger.error(f"    Erreur : {e}")

    # Afficher résultats Phase 2
    print("\n" + "=" * 120)
    print("  PHASE 2 — Top 3 stratégies × 5 méthodes de staking")
    print("=" * 120)
    print(
        f"  {'Config':<30s} {'Paris':>6s} {'Win%':>6s} {'ROI%':>8s} "
        f"{'Profit':>8s} {'Bank':>6s} {'MaxDD':>7s} {'Sharpe':>7s} "
        f"{'MiseMoy':>8s} {'Folds+':>7s} {'Overfit':>8s}"
    )
    print("-" * 120)

    for r in sorted(phase2_results, key=lambda x: x.get("sharpe", -999), reverse=True):
        print(
            f"  {r['name']:<30s} {r['nb_bets']:>6d} {r['win_rate']:>5.1f}% "
            f"{r['roi']:>+7.1f}% {r['profit']:>+7.0f}€ {r['final_bankroll']:>5.0f}€ "
            f"{r['max_dd']:>6.1f}% {r['sharpe']:>7.4f} {r['avg_stake']:>7.1f}€ "
            f"{r['folds_pos']:>2d}/{r['folds_total']:<2d}  {r['overfitting']:>8s}"
        )
    print("=" * 120)

    # Meilleur combo (par Sharpe ratio — meilleur rendement ajusté au risque)
    best_sharpe = max(phase2_results, key=lambda x: x.get("sharpe", -999))
    best_roi = max(phase2_results, key=lambda x: x.get("roi", -999))

    print(f"\n  Meilleur Sharpe : {best_sharpe['name']}")
    print(f"    ROI {best_sharpe['roi']:+.1f}% | Sharpe {best_sharpe['sharpe']:.4f} | DD {best_sharpe['max_dd']:.0f}%")

    print(f"\n  Meilleur ROI : {best_roi['name']}")
    print(f"    ROI {best_roi['roi']:+.1f}% | Sharpe {best_roi['sharpe']:.4f} | DD {best_roi['max_dd']:.0f}%")


if __name__ == "__main__":
    main()
