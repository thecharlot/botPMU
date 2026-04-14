"""
Point d'entrée principal du bot PMU.

Usage :
    python -m src.main history              # Scraping historique complet
    python -m src.main history --start 2024-06-01 --end 2024-12-31
    python -m src.main fetch-tomorrow       # Programme du lendemain
    python -m src.main fetch-today          # Programme du jour
    python -m src.main update-results       # MAJ résultats du jour
    python -m src.main update-results --date 2024-01-15
    python -m src.main init-db              # Créer les tables
    python -m src.main stats                # Stats de la base
    python -m src.main train                # Entraîner le modèle
    python -m src.main train --algo xgboost --target target_place
    python -m src.main evaluate             # Évaluer le modèle
    python -m src.main predict --date 2026-02-25  # Prédictions pour une date
"""

import argparse
import logging
import sys
from datetime import date, datetime
from pathlib import Path

# Ajouter la racine du projet au path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.database.db import get_session, init_db
from src.database.models import Course, Participant, Rapport, Reunion, ScrapingLog


def setup_logging(level: str = "INFO"):
    """Configure le logging."""
    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(exist_ok=True)

    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_dir / "pmu_bot.log", encoding="utf-8"),
        ],
    )


def cmd_init_db(args):
    """Initialise la base de données (crée les tables)."""
    init_db()
    print("Base de données initialisée.")


def cmd_history(args):
    """Lance le scraping historique."""
    from src.collector.scraper import scrape_history

    start = datetime.strptime(args.start, "%Y-%m-%d").date() if args.start else None
    end = datetime.strptime(args.end, "%Y-%m-%d").date() if args.end else None

    stats = scrape_history(start=start, end=end)
    print(f"\nScraping terminé :")
    print(f"  Jours traités : {stats['days']}")
    print(f"  Réunions      : {stats['reunions']}")
    print(f"  Courses       : {stats['courses']}")
    print(f"  Participants  : {stats['participants']}")
    print(f"  Erreurs       : {stats['errors']}")


def cmd_fetch_tomorrow(args):
    """Récupère le programme du lendemain."""
    from src.collector.daily_fetcher import fetch_tomorrow

    stats = fetch_tomorrow()
    print(f"Programme récupéré : {stats['reunions']} réunions, {stats['courses']} courses")


def cmd_fetch_today(args):
    """Récupère le programme du jour."""
    from src.collector.daily_fetcher import fetch_today

    stats = fetch_today()
    print(f"Programme récupéré : {stats['reunions']} réunions, {stats['courses']} courses")


def cmd_update_results(args):
    """Met à jour les résultats."""
    from src.collector.daily_fetcher import update_results

    d = datetime.strptime(args.date, "%Y-%m-%d").date() if args.date else None
    updated = update_results(d=d)
    print(f"Résultats mis à jour : {updated} courses")


def cmd_stats(args):
    """Affiche les statistiques de la base de données."""
    init_db()
    session = get_session()
    try:
        nb_reunions = session.query(Reunion).count()
        nb_courses = session.query(Course).count()
        nb_participants = session.query(Participant).count()
        nb_rapports = session.query(Rapport).count()
        nb_scraping_ok = session.query(ScrapingLog).filter_by(status="OK").count()
        nb_scraping_err = session.query(ScrapingLog).filter_by(status="ERROR").count()

        # Plage de dates
        first = session.query(ScrapingLog).filter_by(status="OK").order_by(
            ScrapingLog.date_scraped
        ).first()
        last = session.query(ScrapingLog).filter_by(status="OK").order_by(
            ScrapingLog.date_scraped.desc()
        ).first()

        print("=" * 50)
        print("  PMU Bot — Statistiques de la base")
        print("=" * 50)
        print(f"  Réunions       : {nb_reunions:>8,}")
        print(f"  Courses        : {nb_courses:>8,}")
        print(f"  Participants   : {nb_participants:>8,}")
        print(f"  Rapports       : {nb_rapports:>8,}")
        print(f"  Jours scrapés  : {nb_scraping_ok:>8,}")
        print(f"  Jours en erreur: {nb_scraping_err:>8,}")
        if first:
            print(f"  Première date  : {first.date_scraped}")
        if last:
            print(f"  Dernière date  : {last.date_scraped}")
        print("=" * 50)
    finally:
        session.close()


def cmd_train(args):
    """Entraîne le modèle ML."""
    from src.features.builder import build_training_set
    from src.model.trainer import train_model, train_ensemble, save_model
    from src.model.evaluation import evaluate_model, print_evaluation

    algo = args.algo
    target = args.target
    model_name = args.name

    print(f"Construction du dataset d'entraînement…")
    df = build_training_set()

    if df.empty:
        print("Pas assez de données pour entraîner. Lancez d'abord le scraping.")
        return

    print(f"Dataset : {len(df)} lignes, {df['id_date'].nunique()} jours")

    if algo == "ensemble":
        print(f"Entraînement ensemble (LightGBM + XGBoost + CatBoost)…")
        results = train_ensemble(df, target=target)
        # Sauvegarder chaque modèle
        for algo_name, result in results.items():
            save_model(result, name=f"{model_name}_{algo_name}")
            evaluation = evaluate_model(result)
            print_evaluation(evaluation)
    else:
        print(f"Entraînement {algo}…")
        result = train_model(df, target=target, algorithm=algo)
        save_model(result, name=model_name)
        evaluation = evaluate_model(result)
        print_evaluation(evaluation)

    print(f"\nModèle(s) sauvegardé(s) dans models/")


def cmd_evaluate(args):
    """Évalue un modèle existant."""
    from src.model.trainer import load_model
    from src.features.builder import build_training_set
    from src.model.evaluation import evaluate_model, print_evaluation
    from src.model.trainer import train_model

    model_name = args.name
    target = args.target

    print(f"Construction du dataset…")
    df = build_training_set()

    if df.empty:
        print("Pas de données disponibles.")
        return

    # Re-train pour avoir df_val et y_pred_proba
    model_data = load_model(model_name)
    result = train_model(
        df,
        target=target or model_data["target"],
        algorithm=model_data["algorithm"],
    )
    evaluation = evaluate_model(result)
    print_evaluation(evaluation)


def cmd_predict(args):
    """Génère les prédictions pour une date."""
    from src.model.predictor import predict_races, get_value_bets, format_predictions_table

    d = datetime.strptime(args.date, "%Y-%m-%d").date() if args.date else (
        date.today() + __import__("datetime").timedelta(days=1)
    )
    model_name = args.name

    print(f"Prédictions pour le {d}…")
    df = predict_races(d, model_name=model_name)

    if df.empty:
        print(f"Aucune course trouvée pour le {d}. Le programme a-t-il été récupéré ?")
        return

    # Afficher toutes les prédictions
    print(format_predictions_table(df))

    # Afficher les value bets
    margin = args.margin
    value = get_value_bets(df, margin=margin)
    if not value.empty:
        print(f"\n  === VALUE BETS (marge {margin:.0%}) ===")
        print(format_predictions_table(value))
    else:
        print(f"\n  Aucun value bet trouvé avec une marge de {margin:.0%}")


def cmd_daily(args):
    """Pipeline quotidien complet : fetch → predict → rapport → notification."""
    from datetime import timedelta

    from src.bankroll import get_bankroll
    from src.collector.daily_fetcher import fetch_tomorrow
    from src.collector.pmu_api import PMUClient
    from src.model.predictor import predict_races, get_value_bets
    from src.report.generator import generate_daily_report, save_report
    from src.report.notifier import send_notifications

    # Date cible
    if args.date:
        target = datetime.strptime(args.date, "%Y-%m-%d").date()
    else:
        target = date.today() + timedelta(days=1)

    model_name = args.name
    margin = args.margin
    # Bankroll dynamique : si l'utilisateur n'a pas spécifié --bankroll, on lit bankroll.json
    bankroll = args.bankroll if args.bankroll != 0 else get_bankroll()
    staking = args.staking

    # 1. Récupérer le programme
    print(f"1/4 — Récupération du programme du {target}…")
    client = PMUClient()
    from src.collector.scraper import scrape_day
    from src.database.db import get_session, init_db
    init_db()
    session = get_session()
    try:
        stats = scrape_day(client, session, target)
        print(f"      {stats['reunions']} réunions, {stats['courses']} courses, {stats['participants']} participants")
    finally:
        session.close()

    # 2. Prédictions
    print(f"2/4 — Calcul des prédictions…")
    predictions = predict_races(target, model_name=model_name)

    if predictions.empty:
        print(f"      Aucune course trouvée pour le {target}.")
        return

    print(f"      {len(predictions)} participants dans "
          f"{predictions[['id_reunion', 'id_course']].drop_duplicates().shape[0]} courses")

    # 3. Sélection des value bets
    print(f"3/4 — Sélection des paris (marge {margin:.0%})…")
    value_bets = get_value_bets(predictions, margin=margin)
    print(f"      {len(value_bets)} paris recommandés")

    # 4. Rapport
    print(f"4/4 — Génération du rapport…")
    staking_params = {}
    if staking == "kelly":
        staking_params["fraction"] = 0.25
    elif staking == "fixed":
        staking_params["amount"] = 2.0

    report = generate_daily_report(
        predictions=predictions,
        value_bets=value_bets,
        target_date=target,
        bankroll=bankroll,
        staking_method=staking,
        staking_params=staking_params,
    )

    # Sauvegarder
    path = save_report(report, target)
    print(f"      Rapport sauvegardé : {path}")

    # Afficher
    print("\n" + "=" * 70)
    print(report)
    print("=" * 70)

    # Notifications
    send_notifications(report, subject=f"PMU Bot — Recommandations du {target.strftime('%d/%m/%Y')}")

    print(f"\nTerminé.")


def cmd_backtest(args):
    """Lance un backtest walk-forward."""
    from src.features.builder import build_training_set
    from src.strategy.backtest import backtest_walkforward, print_backtest_results

    print("Construction du dataset…")
    df = build_training_set()

    if df.empty:
        print("Pas de données disponibles.")
        return

    print(f"Dataset : {len(df)} lignes, {df['id_date'].nunique()} jours\n")

    strategy_params = {}
    if args.strategy == "value_betting":
        strategy_params["margin"] = args.margin
    elif args.strategy == "top_confidence":
        strategy_params["min_confidence"] = args.min_confidence
        strategy_params["max_bets_per_day"] = args.max_bets

    staking_params = {}
    if args.staking == "kelly":
        staking_params["fraction"] = args.kelly_fraction
    elif args.staking == "fixed":
        staking_params["amount"] = args.fixed_amount

    bt = backtest_walkforward(
        df=df,
        algorithm=args.algo,
        target=args.target,
        strategy=args.strategy,
        strategy_params=strategy_params,
        staking_method=args.staking,
        staking_params=staking_params,
        initial_bankroll=args.bankroll,
        train_months=args.train_months,
        test_months=args.test_months,
        step_months=args.step_months,
    )

    print_backtest_results(bt)


def main():
    parser = argparse.ArgumentParser(
        description="PMU Bot — Collecte et analyse de données hippiques",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Niveau de logging",
    )
    subparsers = parser.add_subparsers(dest="command", help="Commande à exécuter")

    # init-db
    subparsers.add_parser("init-db", help="Initialiser la base de données")

    # history
    p_hist = subparsers.add_parser("history", help="Scraping historique")
    p_hist.add_argument("--start", help="Date de début (YYYY-MM-DD)")
    p_hist.add_argument("--end", help="Date de fin (YYYY-MM-DD)")

    # fetch-tomorrow
    subparsers.add_parser("fetch-tomorrow", help="Programme du lendemain")

    # fetch-today
    subparsers.add_parser("fetch-today", help="Programme du jour")

    # update-results
    p_res = subparsers.add_parser("update-results", help="MAJ résultats")
    p_res.add_argument("--date", help="Date à mettre à jour (YYYY-MM-DD)")

    # stats
    subparsers.add_parser("stats", help="Statistiques de la base")

    # train
    p_train = subparsers.add_parser("train", help="Entraîner le modèle ML")
    p_train.add_argument(
        "--algo", default="lightgbm",
        choices=["lightgbm", "xgboost", "catboost", "ensemble"],
        help="Algorithme (défaut: lightgbm)",
    )
    p_train.add_argument(
        "--target", default="target_win",
        choices=["target_win", "target_place"],
        help="Target à prédire (défaut: target_win)",
    )
    p_train.add_argument("--name", default="model_v2", help="Nom du modèle")

    # evaluate
    p_eval = subparsers.add_parser("evaluate", help="Évaluer un modèle")
    p_eval.add_argument("--name", default="model_v2", help="Nom du modèle")
    p_eval.add_argument("--target", default=None, help="Target (auto si non spécifié)")

    # predict
    p_pred = subparsers.add_parser("predict", help="Prédictions pour une date")
    p_pred.add_argument("--date", help="Date à prédire (YYYY-MM-DD, défaut: demain)")
    p_pred.add_argument("--name", default="model_v2", help="Nom du modèle")
    p_pred.add_argument("--margin", type=float, default=0.15, help="Marge value betting")

    # daily
    p_daily = subparsers.add_parser("daily", help="Pipeline quotidien complet")
    p_daily.add_argument("--date", help="Date cible (YYYY-MM-DD, défaut: demain)")
    p_daily.add_argument("--name", default="model_v2", help="Nom du modèle")
    p_daily.add_argument("--margin", type=float, default=0.15, help="Marge value betting")
    p_daily.add_argument("--bankroll", type=float, default=0, help="Bankroll (€, 0=auto depuis bankroll.json)")
    p_daily.add_argument(
        "--staking", default="kelly",
        choices=["fixed", "kelly", "proportional"],
        help="Méthode de mise",
    )

    # backtest
    p_bt = subparsers.add_parser("backtest", help="Backtest walk-forward")
    p_bt.add_argument(
        "--algo", default="lightgbm",
        choices=["lightgbm", "xgboost", "catboost"],
        help="Algorithme ML",
    )
    p_bt.add_argument(
        "--target", default="target_win",
        choices=["target_win", "target_place"],
        help="Target",
    )
    p_bt.add_argument(
        "--strategy", default="value_betting",
        choices=["value_betting", "top_confidence", "filtered"],
        help="Stratégie de sélection",
    )
    p_bt.add_argument(
        "--staking", default="kelly",
        choices=["fixed", "kelly", "proportional"],
        help="Méthode de mise",
    )
    p_bt.add_argument("--bankroll", type=float, default=1000, help="Bankroll initiale (€)")
    p_bt.add_argument("--margin", type=float, default=0.15, help="Marge value betting")
    p_bt.add_argument("--min-confidence", type=float, default=0.20, help="Confiance min (top_confidence)")
    p_bt.add_argument("--max-bets", type=int, default=5, help="Max paris/jour (top_confidence)")
    p_bt.add_argument("--kelly-fraction", type=float, default=0.25, help="Fraction Kelly (0.25=quart)")
    p_bt.add_argument("--fixed-amount", type=float, default=2.0, help="Mise fixe (€)")
    p_bt.add_argument("--train-months", type=int, default=6, help="Mois d'entraînement par fold")
    p_bt.add_argument("--test-months", type=int, default=2, help="Mois de test par fold")
    p_bt.add_argument("--step-months", type=int, default=2, help="Mois d'avancement entre folds")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return

    setup_logging(args.log_level)

    commands = {
        "init-db": cmd_init_db,
        "history": cmd_history,
        "fetch-tomorrow": cmd_fetch_tomorrow,
        "fetch-today": cmd_fetch_today,
        "update-results": cmd_update_results,
        "stats": cmd_stats,
        "train": cmd_train,
        "evaluate": cmd_evaluate,
        "predict": cmd_predict,
        "daily": cmd_daily,
        "backtest": cmd_backtest,
    }
    commands[args.command](args)


if __name__ == "__main__":
    main()
