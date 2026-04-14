"""Simple scheduler — replacement for cron on containers where cron doesn't work.

Même pattern que le bot_trading_US.

Usage:
    nohup python -m src.scheduler &

Runs in background:
- Chaque jour à 21:00 → pipeline quotidien (fetch programme demain + prédictions + rapport + Telegram)
- Chaque jour à 23:00 → MAJ résultats du jour (arrivées, rapports définitifs)
- Polling Telegram toutes les 30s → synchro bankroll (ex: "bankroll 45" ou "br 45")
"""

import re
import sys
import time
import logging
from datetime import date, datetime, timedelta
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(PROJECT_ROOT / "pmu_bot.log"),
    ],
)
logger = logging.getLogger(__name__)

# Regex pour détecter un message de synchro bankroll
# Formats acceptés : "bankroll 45", "br 45", "bankroll=45", "br=45€", "BANKROLL 45.50"
BANKROLL_RE = re.compile(
    r"^\s*(?:bankroll|br)\s*[=: ]?\s*(\d+(?:[.,]\d+)?)\s*€?\s*$",
    re.IGNORECASE,
)


def _load_telegram_config() -> dict:
    """Charge la config Telegram depuis config.local.yaml."""
    import yaml

    config_dir = PROJECT_ROOT / "config"
    local_path = config_dir / "config.local.yaml"
    if local_path.exists():
        with open(local_path) as f:
            cfg = yaml.safe_load(f) or {}
        return cfg.get("telegram", {})
    return {}


def _send_telegram_message(text: str, config: dict | None = None) -> bool:
    """Envoie un message Telegram (utile pour répondre au user)."""
    if config is None:
        config = _load_telegram_config()
    token = config.get("bot_token")
    chat_id = config.get("chat_id")
    if not token or not chat_id:
        return False
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    try:
        resp = requests.post(url, json={
            "chat_id": chat_id,
            "text": text,
            "disable_web_page_preview": True,
        }, timeout=15)
        return resp.status_code == 200
    except Exception:
        return False


def poll_telegram_bankroll(last_update_id: int) -> int:
    """
    Vérifie les nouveaux messages Telegram pour synchro bankroll.

    Formats reconnus : "bankroll 45", "br 45", "bankroll=45€", etc.
    Retourne le dernier update_id traité.
    """
    from src.bankroll import get_bankroll, set_bankroll

    config = _load_telegram_config()
    token = config.get("bot_token")
    chat_id = str(config.get("chat_id", ""))

    if not token or not chat_id:
        return last_update_id

    url = f"https://api.telegram.org/bot{token}/getUpdates"
    params = {"timeout": 0, "allowed_updates": ["message"]}
    if last_update_id > 0:
        params["offset"] = last_update_id + 1

    try:
        resp = requests.get(url, params=params, timeout=15)
        if resp.status_code != 200:
            return last_update_id
        data = resp.json()
    except Exception as e:
        logger.debug(f"Telegram polling error: {e}")
        return last_update_id

    if not data.get("ok"):
        return last_update_id

    for update in data.get("result", []):
        uid = update["update_id"]
        if uid > last_update_id:
            last_update_id = uid

        msg = update.get("message", {})
        # Vérifier que c'est bien notre chat
        if str(msg.get("chat", {}).get("id", "")) != chat_id:
            continue

        text = msg.get("text", "").strip()

        # Commande /help
        if text.lower() in ("/help", "help", "/start"):
            help_text = (
                "🏇 PMU Bot v3 — Commandes\n"
                "\n"
                "📊 Consulter la bankroll :\n"
                "  br\n"
                "\n"
                "💰 Modifier la bankroll :\n"
                "  br 45\n"
                "  br 62.50\n"
                "  br=38€\n"
                "\n"
                "🔄 Recalculer les recos :\n"
                "  recalc\n"
                "\n"
                "❓ Aide :\n"
                "  help\n"
                "\n"
                "📬 Chaque jour :\n"
                "  10h00 → recommandations placé (mise adaptative bankroll/44)\n"
                "  22h30 → bilan + MAJ bankroll\n"
                "\n"
                "📈 Stratégie : EV placé (cote 2-10, edge >10%)"
            )
            _send_telegram_message(help_text, config)
            continue

        # Commande recalc → relance le rapport avec la bankroll actuelle
        if text.lower() in ("/recalc", "recalc"):
            _send_telegram_message("🔄 Recalcul en cours…", config)
            try:
                run_recalc_pipeline()
                logger.info("Recalc pipeline OK (déclenché par Telegram)")
            except Exception as e:
                _send_telegram_message(f"Erreur recalc : {e}", config)
                logger.error(f"Recalc failed: {e}", exc_info=True)
            continue

        # Commande /bankroll ou /br (affiche la bankroll actuelle)
        if text.lower() in ("/bankroll", "/br", "bankroll", "br"):
            current = get_bankroll()
            _send_telegram_message(f"Bankroll actuelle : {current:.2f}€", config)
            continue

        # Synchro bankroll
        match = BANKROLL_RE.match(text)
        if match:
            amount_str = match.group(1).replace(",", ".")
            amount = float(amount_str)
            old = get_bankroll()
            set_bankroll(amount, reason="synchro Telegram")
            _send_telegram_message(
                f"Bankroll mise à jour : {old:.2f}€ → {amount:.2f}€",
                config,
            )
            logger.info(f"Bankroll synchro Telegram : {old:.2f}€ → {amount:.2f}€")

    return last_update_id


def _select_bets(predictions):
    """Sélectionne les paris avec la stratégie EV placé (V3 : EV>10%, cote 2-10, placé)."""
    from src.strategy.value_betting import STRATEGIES
    strategy_fn = STRATEGIES["ev"]
    return strategy_fn(
        predictions,
        min_ev=0.10,
        min_proba=0.20,
        min_cote=2.0,
        max_cote=10.0,
        max_bets_per_day=3,
        place_mode=True,
    )


def _select_bets_win_shadow(predictions):
    """Sélection shadow : stratégie win_ensemble_ev5 (gagnant, EV>5%, cote 3-99)."""
    from src.strategy.value_betting import STRATEGIES
    strategy_fn = STRATEGIES["ev"]
    return strategy_fn(
        predictions,
        min_ev=0.05,
        min_proba=0.08,
        min_cote=3.0,
        max_cote=99.0,
        max_bets_per_day=5,
        place_mode=False,
    )


def run_recalc_pipeline():
    """Recalcule le rapport — relance le pipeline matin complet."""
    logger.info("=== Recalc → relance du pipeline matin ===")
    run_morning_pipeline()


def run_fetch_programme():
    """Fetch le programme de demain (participants, sans cotes). Silencieux."""
    from src.collector.pmu_api import PMUClient
    from src.collector.scraper import scrape_day
    from src.database.db import get_session, init_db

    tomorrow = date.today() + timedelta(days=1)
    logger.info(f"=== Fetch programme du {tomorrow} ===")

    init_db()
    client = PMUClient()
    session = get_session()
    try:
        stats = scrape_day(client, session, tomorrow)
        logger.info(f"Programme : {stats['reunions']} réunions, {stats['courses']} courses, {stats['participants']} participants")
    except Exception as e:
        logger.error(f"Erreur fetch programme : {e}")
    finally:
        session.close()


def _refresh_odds(client, session, d):
    """Met à jour les cotes (probable + direct) pour tous les participants d'une date."""
    from src.database.models import Reunion, Course, Participant
    import requests

    updated = 0
    reunions = session.query(Reunion).filter_by(date_reunion=d).all()
    for reunion in reunions:
        for course in reunion.courses:
            participants_data = client.get_participants(d, reunion.num_officiel, course.num_externe)
            if not participants_data:
                continue
            # Indexer les participants en base par num_pmu
            db_parts = {p.num_pmu: p for p in course.participants}
            for p_data in participants_data:
                num = p_data.get("numPmu")
                if num not in db_parts:
                    continue
                p = db_parts[num]
                # Mettre à jour les cotes
                rapport_ref = p_data.get("dernierRapportReference", {})
                rapport_dir = p_data.get("dernierRapportDirect", {})
                new_probable = rapport_ref.get("rapport") if isinstance(rapport_ref, dict) else None
                new_direct = rapport_dir.get("rapport") if isinstance(rapport_dir, dict) else None
                if new_probable and new_probable > 0:
                    p.cote_probable = new_probable
                    updated += 1
                if new_direct and new_direct > 0:
                    p.cote_direct = new_direct

    # Fallback : si aucune cote trouvée, essayer l'endpoint pronostics
    _refresh_odds.used_fallback = False
    if updated == 0:
        _refresh_odds.used_fallback = True
        logger.info("Aucune cote via participants, fallback pronostics...")
        d_str = d.strftime("%d%m%Y")
        for reunion in reunions:
            for course in reunion.courses:
                db_parts = {p.num_pmu: p for p in course.participants}
                try:
                    url = (
                        f"{client.base_offline}/programme/{d_str}"
                        f"/R{reunion.num_officiel}/C{course.num_externe}/pronostics"
                    )
                    resp = requests.get(url, timeout=10)
                    if not resp.ok:
                        continue
                    data = resp.json()
                    for s in data.get("selection", []):
                        num = s.get("num_partant")
                        cote_str = s.get("cote_prob", "")
                        if num not in db_parts or not cote_str:
                            continue
                        # Convertir "4/1" en 4.0
                        if "/" in str(cote_str):
                            parts = str(cote_str).split("/")
                            cote = float(parts[0]) / float(parts[1])
                        else:
                            cote = float(cote_str)
                        if cote > 0:
                            db_parts[num].cote_probable = cote
                            updated += 1
                except Exception as e:
                    logger.debug(f"Pronostics R{reunion.num_officiel}C{course.num_externe}: {e}")

    session.commit()
    return updated


def _save_pending_bets(value_bets, today, bankroll):
    """Sauvegarde les paris du jour avec toutes les données modèle pour tracking."""
    import csv

    pending_path = PROJECT_ROOT / "data" / "bets_pending.csv"
    staker = None

    rows = []
    for _, row in value_bets.iterrows():
        cote = row.get("m_cote", 0)
        cote_place = cote / 3.0 if cote > 0 else 0
        proba = row.get("pred_proba", 0)
        ev = proba * cote_place - 1 if cote_place > 0 else 0

        # Calcul de la mise (survival)
        if staker is None:
            from src.strategy.kelly import STAKING_METHODS
            staker = STAKING_METHODS["survival"]
        mise = staker(bankroll=bankroll, pred_proba=proba, cote=cote)

        rows.append({
            "date": str(today),
            "reunion": int(row.get("id_reunion", 0)),
            "course": int(row.get("id_course", 0)),
            "hippodrome": str(row.get("id_hippodrome", "")),
            "num_pmu": int(row.get("id_num_pmu", 0)),
            "cheval": str(row.get("id_cheval", "")),
            "jockey": str(row.get("id_jockey", "")),
            "entraineur": str(row.get("id_entraineur", "")),
            "discipline": int(row.get("r_discipline", -1)),
            "nb_partants": int(row.get("r_nb_partants", 0)),
            "cote_gagnant_matin": round(cote, 2),
            "cote_place_estimee": round(cote_place, 2),
            "pred_proba": round(proba, 4),
            "ev": round(ev, 4),
            "stake": round(mise, 1),
            "rang_cote": int(row.get("m_rang_cote", 0)),
            "est_favori": int(row.get("m_est_favori", 0)),
        })

    if rows:
        fieldnames = list(rows[0].keys())
        with open(pending_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        logger.info(f"Pending bets sauvegardés : {len(rows)} paris → {pending_path}")


def _save_shadow_bets(shadow_bets, today):
    """Sauvegarde les paris shadow (win_ensemble_ev5) pour tracking comparatif."""
    import csv

    shadow_path = PROJECT_ROOT / "data" / "shadow_pending.csv"
    rows = []
    for _, row in shadow_bets.iterrows():
        cote = row.get("m_cote", 0)
        proba = row.get("pred_proba", 0)
        ev = proba * cote - 1 if cote > 0 else 0

        rows.append({
            "date": str(today),
            "reunion": int(row.get("id_reunion", 0)),
            "course": int(row.get("id_course", 0)),
            "hippodrome": str(row.get("id_hippodrome", "")),
            "num_pmu": int(row.get("id_num_pmu", 0)),
            "cheval": str(row.get("id_cheval", "")),
            "cote_gagnant_matin": round(cote, 2),
            "pred_proba": round(proba, 4),
            "ev": round(ev, 4),
            "rang_cote": int(row.get("m_rang_cote", 0)),
        })

    if rows:
        fieldnames = list(rows[0].keys())
        with open(shadow_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        logger.info(f"Shadow bets sauvegardés : {len(rows)} paris → {shadow_path}")


def run_morning_pipeline():
    """Pipeline du matin : re-fetch avec cotes → prédictions → rapport → Telegram."""
    from src.bankroll import get_bankroll
    from src.collector.pmu_api import PMUClient
    from src.collector.scraper import scrape_day
    from src.database.db import get_session, init_db
    from src.model.predictor import predict_races_ensemble
    from src.report.generator import generate_daily_report, save_report
    from src.report.notifier import send_notifications

    today = date.today()
    logger.info(f"=== Pipeline matin pour le {today} ===")

    # 1. Mettre à jour les cotes du jour (le programme a été fetché la veille sans cotes)
    init_db()
    client = PMUClient()
    session = get_session()
    odds_from_fallback = False
    try:
        updated = _refresh_odds(client, session, today)
        logger.info(f"Cotes mises à jour : {updated} participants")
        odds_from_fallback = getattr(_refresh_odds, "used_fallback", False)
        if updated == 0:
            logger.warning("Aucune cote disponible — API PMU pas encore à jour, retry plus tard")
            raise RuntimeError("Cotes indisponibles")
    except Exception as e:
        logger.error(f"Erreur MAJ cotes : {e}")
        return
    finally:
        session.close()

    # 2. Prédictions (ensemble V3)
    try:
        predictions = predict_races_ensemble(today)
    except Exception as e:
        logger.error(f"Erreur prédiction : {e}")
        return

    if predictions.empty:
        logger.warning(f"Aucune course trouvée pour le {today}")
        return

    # 2b. Exclure les participants sans cote
    before_cote = len(predictions)
    predictions = predictions[predictions["m_cote"] > 0]
    if before_cote != len(predictions):
        logger.info(f"Filtre cote>0 : {before_cote} → {len(predictions)} participants")

    # 2c. Filtrer : ne garder que les réunions jouables en placé sur PMU.fr
    #     Critère : au moins une course avec E_SIMPLE_PLACE en vente
    try:
        prog = client.get_programme(today)
        if prog and "reunions" in prog:
            playable_nums = set()
            for r in prog["reunions"]:
                for c in r.get("courses", []):
                    for p in c.get("paris", []):
                        if p.get("typePari") == "E_SIMPLE_PLACE" and p.get("enVente"):
                            playable_nums.add(r["numOfficiel"])
                            break
                    else:
                        continue
                    break
            before = len(predictions)
            predictions = predictions[predictions["id_reunion"].isin(playable_nums)]
            logger.info(f"Filtre PMU.fr : {before} → {len(predictions)} participants (réunions jouables: {sorted(playable_nums)})")
        else:
            logger.warning("Impossible de récupérer le programme pour filtrer les réunions")
    except Exception as e:
        logger.warning(f"Erreur filtre réunions PMU.fr : {e}")

    if predictions.empty:
        logger.warning("Aucune prédiction après filtre PMU.fr")
        return

    # 3. Sélection des paris (EV placé V3: edge >10%, cote 2-10, proba >20%)
    # D'abord compter combien passent les filtres sans le cap
    from src.strategy.value_betting import STRATEGIES as _strats
    _all_eligible = _strats["ev"](predictions, min_ev=0.10, min_proba=0.20, min_cote=2.0, max_cote=10.0, max_bets_per_day=999, place_mode=True)
    logger.info(f"{len(_all_eligible)} paris éligibles avant cap (sur {len(predictions)} participants)")

    value_bets = _select_bets(predictions)
    logger.info(f"{len(value_bets)} paris sélectionnés (stratégie EV placé V3)")

    # 3b. Shadow : sélection gagnant (win_ensemble_ev5) pour comparaison
    shadow_bets = _select_bets_win_shadow(predictions)
    logger.info(f"{len(shadow_bets)} shadow bets (stratégie win_ensemble_ev5)")
    _save_shadow_bets(shadow_bets, today)

    # 4. Sauvegarder les paris pour tracking (avant le rapport)
    bankroll = get_bankroll()
    _save_pending_bets(value_bets, today, bankroll)

    # 5. Rapport (mise survie : bankroll/44)
    report = generate_daily_report(
        predictions=predictions,
        value_bets=value_bets,
        target_date=today,
        bankroll=bankroll,
        staking_method="survival",
    )
    path = save_report(report, today)
    logger.info(f"Rapport sauvegardé : {path}")

    # 6. Notifications
    try:
        send_notifications(
            report,
            subject=f"PMU Bot — Recommandations du {today.strftime('%d/%m/%Y')}",
        )
        if odds_from_fallback:
            _send_telegram_message(
                "⚠️ ATTENTION : les cotes API PMU étaient indisponibles ce matin. "
                "Les cotes utilisées proviennent des pronostics (moins fiables). "
                "Vérifiez les cotes réelles sur l'appli avant de jouer."
            )
    except Exception as e:
        logger.error(f"Erreur notification : {e}")

    # 7. Envoyer le shadow signal (gagnant) sur Telegram
    if not shadow_bets.empty:
        lines = [f"--- Shadow GAGNANT (ne pas jouer) ---"]
        for _, row in shadow_bets.iterrows():
            cote = row.get("m_cote", 0)
            proba = row.get("pred_proba", 0)
            ev = proba * cote - 1 if cote > 0 else 0
            lines.append(
                f"R{int(row.get('id_reunion',0))}C{int(row.get('id_course',0))} "
                f"{row.get('id_hippodrome','')} — N°{int(row.get('id_num_pmu',0))} "
                f"{row.get('id_cheval','')}\n"
                f"  Gagnant | Cote {cote:.1f} | EV {ev:+.0%} | Proba {proba:.0%}"
            )
        try:
            _send_telegram_message("\n".join(lines))
        except Exception as e:
            logger.error(f"Erreur envoi shadow : {e}")


def _save_bet_history(today, bet_details):
    """Fusionne les données matin (pending) + soir (résultats) → bet_history.csv."""
    import csv

    history_path = PROJECT_ROOT / "data" / "bet_history.csv"
    pending_path = PROJECT_ROOT / "data" / "bets_pending.csv"

    # Charger les données matin (pred_proba, ev, cote_matin, etc.)
    pending_data = {}
    if pending_path.exists():
        try:
            with open(pending_path, encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    key = (int(row["reunion"]), int(row["course"]), int(row["num_pmu"]))
                    pending_data[key] = row
        except Exception as e:
            logger.warning(f"Erreur lecture pending bets: {e}")

    # Construire les lignes finales
    fieldnames = [
        "date", "reunion", "course", "hippodrome", "num_pmu", "cheval",
        "jockey", "entraineur", "discipline", "nb_partants",
        "cote_gagnant_matin", "cote_place_estimee", "pred_proba", "ev",
        "rang_cote", "est_favori", "stake",
        "position", "cote_finale_gagnant", "rapport_place_reel",
        "won", "profit",
    ]

    rows = []
    for det in bet_details:
        key = (det["reunion"], det["course"], det["num_pmu"])
        morning = pending_data.get(key, {})

        rows.append({
            "date": str(today),
            "reunion": det["reunion"],
            "course": det["course"],
            "hippodrome": morning.get("hippodrome", ""),
            "num_pmu": det["num_pmu"],
            "cheval": morning.get("cheval", ""),
            "jockey": morning.get("jockey", ""),
            "entraineur": morning.get("entraineur", ""),
            "discipline": morning.get("discipline", ""),
            "nb_partants": morning.get("nb_partants", ""),
            "cote_gagnant_matin": morning.get("cote_gagnant_matin", ""),
            "cote_place_estimee": morning.get("cote_place_estimee", ""),
            "pred_proba": morning.get("pred_proba", ""),
            "ev": morning.get("ev", ""),
            "rang_cote": morning.get("rang_cote", ""),
            "est_favori": morning.get("est_favori", ""),
            "stake": morning.get("stake", ""),
            "position": det.get("position", ""),
            "cote_finale_gagnant": det.get("cote_finale_gagnant", ""),
            "rapport_place_reel": det.get("rapport_place_reel", ""),
            "won": det["won"],
            "profit": det["profit"],
        })

    # Appendre au fichier historique (créer si nécessaire)
    file_exists = history_path.exists()
    try:
        with open(history_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not file_exists:
                writer.writeheader()
            writer.writerows(rows)
        logger.info(f"Historique paris : {len(rows)} paris ajoutés → {history_path}")
    except Exception as e:
        logger.error(f"Erreur sauvegarde historique : {e}")


def run_update_results():
    """Met à jour les résultats du jour + bankroll automatique."""
    from src.bankroll import get_bankroll, update_after_bets
    from src.collector.daily_fetcher import update_results
    from src.database.db import get_session, init_db
    from src.database.models import Course, Participant, Rapport, Reunion

    today = date.today()
    logger.info(f"=== MAJ résultats du {today} ===")

    # 1. MAJ résultats en base
    try:
        updated = update_results(d=today)
        logger.info(f"Résultats mis à jour : {updated} courses")
    except Exception as e:
        logger.error(f"Erreur MAJ résultats : {e}")
        return

    # 2. Vérifier s'il y avait un rapport avec des paris aujourd'hui
    report_path = PROJECT_ROOT / "reports" / f"rapport_{today.strftime('%Y-%m-%d')}.md"
    if not report_path.exists():
        logger.info("Pas de rapport aujourd'hui, pas de MAJ bankroll")
        return

    # 3. Lire le rapport pour extraire les paris joués
    #    On cherche les lignes "R1C3 ... N°7 ... Cote 5.2 | Mise 12€"
    import re
    bets_played = []
    try:
        content = report_path.read_text(encoding="utf-8")
        # Pattern : R{reunion}C{course} ... N°{num} ... Cote {cote} ... Mise {mise}€
        bet_re = re.compile(
            r"R(\d+)C(\d+)\s+.+?—\s+N°(\d+)\s+.+\n"
            r"\s+\S+\s+\|\s+Cote\s+([\d.]+)\s+\|.*?Mise\s+(\d+)€"
        )
        for m in bet_re.finditer(content):
            reunion, course, num, cote, mise = m.groups()
            bets_played.append({
                "reunion": int(reunion),
                "course": int(course),
                "num": int(num),
                "cote": float(cote),
                "stake": float(mise),
            })
    except Exception as e:
        logger.error(f"Erreur lecture rapport : {e}")
        return

    if not bets_played:
        logger.info("Aucun pari dans le rapport, pas de MAJ bankroll")
        return

    # 4. Vérifier les résultats en base pour chaque pari (placé = top 3)
    init_db()
    session = get_session()
    try:
        results = []
        bet_details = []  # Pour le tracking détaillé
        for bet in bets_played:
            participant = (
                session.query(Participant)
                .join(Course)
                .join(Reunion)
                .filter(
                    Reunion.date_reunion == today,
                    Reunion.num_officiel == bet["reunion"],
                    Course.num_externe == bet["course"],
                    Participant.num_pmu == bet["num"],
                )
                .first()
            )

            won = False
            payout_cote = bet["cote"] / 3.0  # estimation placé par défaut
            position = None
            cote_finale_gagnant = None
            rapport_place_reel = None

            if participant:
                position = participant.ordre_arrivee
                # Cote finale gagnant
                cote_finale_gagnant = participant.cote_direct or participant.cote_probable

                # Vérifier via le rapport E_SIMPLE_PLACE (pool INTERNET / PMU.fr)
                # Fallback sur SIMPLE_PLACE (pool PDV) pour les données historiques
                rapport = session.query(Rapport).filter(
                    Rapport.course_id == participant.course_id,
                    Rapport.type_pari == "E_SIMPLE_PLACE",
                    Rapport.combinaison.like(f"{bet['num']}|%"),
                ).first()
                if not rapport:
                    rapport = session.query(Rapport).filter(
                        Rapport.course_id == participant.course_id,
                        Rapport.type_pari == "SIMPLE_PLACE",
                        Rapport.combinaison.like(f"{bet['num']}|%"),
                    ).first()
                if rapport and rapport.rapport:
                    won = True
                    payout_cote = rapport.rapport
                    rapport_place_reel = rapport.rapport
                elif participant.ordre_arrivee and participant.ordre_arrivee <= 3:
                    won = True  # fallback sur ordre_arrivee

            profit = (bet["stake"] * payout_cote - bet["stake"]) if won else -bet["stake"]

            results.append({
                "stake": bet["stake"],
                "cote": payout_cote,
                "won": won,
            })

            bet_details.append({
                "reunion": bet["reunion"],
                "course": bet["course"],
                "num_pmu": bet["num"],
                "position": position,
                "cote_finale_gagnant": cote_finale_gagnant,
                "rapport_place_reel": rapport_place_reel,
                "won": won,
                "profit": round(profit, 2),
            })

        # 5. MAJ bankroll
        old = get_bankroll()
        update_after_bets(results)
        new = get_bankroll()
        diff = new - old

        logger.info(f"Bankroll MAJ auto : {old:.2f}€ → {new:.2f}€ ({diff:+.2f}€)")

        # 6. Sauvegarder l'historique complet des paris
        _save_bet_history(today, bet_details)

        # Notifier sur Telegram
        emoji = "📈" if diff >= 0 else "📉"
        nb_won = sum(1 for r in results if r["won"])
        _send_telegram_message(
            f"{emoji} Résultats du jour : {nb_won}/{len(results)} placé(s)\n"
            f"Bankroll : {old:.2f}€ → {new:.2f}€ ({diff:+.2f}€)",
        )

        # 7. Shadow : vérifier les résultats gagnant
        _update_shadow_results(today, session)
    finally:
        session.close()


def _update_shadow_results(today, session):
    """Vérifie les résultats des shadow bets (gagnant) et les sauvegarde."""
    import csv
    from src.database.models import Participant, Course, Reunion, Rapport

    shadow_pending = PROJECT_ROOT / "data" / "shadow_pending.csv"
    shadow_history = PROJECT_ROOT / "data" / "shadow_history.csv"

    if not shadow_pending.exists():
        return

    # Lire les shadow bets du matin
    shadows = []
    try:
        with open(shadow_pending, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                shadows.append(row)
    except Exception as e:
        logger.warning(f"Erreur lecture shadow pending: {e}")
        return

    if not shadows:
        return

    results = []
    total_profit = 0
    nb_won = 0

    for s in shadows:
        reunion = int(s["reunion"])
        course = int(s["course"])
        num = int(s["num_pmu"])
        cote_matin = float(s["cote_gagnant_matin"])

        participant = (
            session.query(Participant)
            .join(Course)
            .join(Reunion)
            .filter(
                Reunion.date_reunion == today,
                Reunion.num_officiel == reunion,
                Course.num_externe == course,
                Participant.num_pmu == num,
            )
            .first()
        )

        position = None
        won = False
        rapport_gagnant = None

        if participant:
            position = participant.ordre_arrivee

            # Chercher rapport E_SIMPLE_GAGNANT
            rapport = session.query(Rapport).filter(
                Rapport.course_id == participant.course_id,
                Rapport.type_pari == "E_SIMPLE_GAGNANT",
                Rapport.combinaison.like(f"{num}|%"),
            ).first()
            if not rapport:
                rapport = session.query(Rapport).filter(
                    Rapport.course_id == participant.course_id,
                    Rapport.type_pari == "SIMPLE_GAGNANT",
                    Rapport.combinaison.like(f"{num}|%"),
                ).first()

            if rapport and rapport.rapport:
                won = True
                rapport_gagnant = rapport.rapport
            elif position == 1:
                won = True

        profit = (rapport_gagnant - 1) if (won and rapport_gagnant) else -1.0

        total_profit += profit
        if won:
            nb_won += 1

        results.append({
            **s,
            "position": position,
            "rapport_gagnant_reel": rapport_gagnant,
            "won": won,
            "profit": round(profit, 2),
        })

    # Sauvegarder dans shadow_history.csv
    if results:
        fieldnames = list(results[0].keys())
        file_exists = shadow_history.exists()
        try:
            with open(shadow_history, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                if not file_exists:
                    writer.writeheader()
                writer.writerows(results)
            logger.info(f"Shadow history : {len(results)} paris ajoutés → {shadow_history}")
        except Exception as e:
            logger.error(f"Erreur sauvegarde shadow history : {e}")

    # Notifier sur Telegram
    _send_telegram_message(
        f"--- Shadow GAGNANT résultats ---\n"
        f"{nb_won}/{len(results)} gagnant(s) | Profit fictif : {total_profit:+.2f}€"
    )


def main():
    logger.info(
        "PMU Scheduler started — "
        "22:30 résultats + 23:00 fetch programme + 10:00 prédictions + Telegram polling"
    )

    last_fetch = None
    last_update = None
    last_morning = None

    # Si le scheduler redémarre en cours de journée, vérifier si le signal a déjà été envoyé
    pending_path = PROJECT_ROOT / "data" / "bets_pending.csv"
    if pending_path.exists():
        try:
            import csv
            with open(pending_path) as f:
                reader = csv.DictReader(f)
                first = next(reader, None)
                if first and first.get("date") == datetime.now().strftime("%Y-%m-%d"):
                    last_morning = datetime.now().strftime("%Y-%m-%d")
                    logger.info("Signal déjà envoyé aujourd'hui (bets_pending.csv détecté)")
        except Exception:
            pass
    last_telegram_id = 0

    # Initialiser le polling Telegram (consommer les anciens messages)
    try:
        last_telegram_id = poll_telegram_bankroll(0)
        logger.info(f"Telegram polling initialisé (last_update_id={last_telegram_id})")
    except Exception as e:
        logger.warning(f"Telegram polling init failed: {e}")

    while True:
        now = datetime.now()
        today_str = now.strftime("%Y-%m-%d")
        hour, minute = now.hour, now.minute

        # 10:00 → prédictions du jour (cotes disponibles) + rapport Telegram
        # Si les cotes ne sont pas dispo à 10h, retry à 10:30, 11:00, 11:30
        if hour == 10 and minute == 0 and last_morning != today_str:
            logger.info("=== TRIGGER: Morning pipeline (10:00) ===")
            try:
                run_morning_pipeline()
                last_morning = today_str
            except Exception as e:
                logger.error(f"Morning pipeline failed: {e}", exc_info=True)

        if last_morning != today_str and hour in (10, 11) and minute == 30:
            logger.info(f"=== RETRY: Morning pipeline ({hour}:{minute:02d}) ===")
            try:
                run_morning_pipeline()
                last_morning = today_str
            except Exception as e:
                logger.error(f"Morning pipeline retry failed: {e}", exc_info=True)

        # 22:30 → MAJ résultats du jour + bankroll auto + message Telegram bilan
        if hour == 22 and minute == 30 and last_update != today_str:
            last_update = today_str
            logger.info("=== TRIGGER: Results update (20:30) ===")
            try:
                run_update_results()
            except Exception as e:
                logger.error(f"Results update failed: {e}", exc_info=True)

        # 23:00 → fetch programme de demain (silencieux, pas de Telegram)
        if hour == 23 and minute == 0 and last_fetch != today_str:
            last_fetch = today_str
            logger.info("=== TRIGGER: Fetch programme demain (21:00) ===")
            try:
                run_fetch_programme()
            except Exception as e:
                logger.error(f"Fetch programme failed: {e}", exc_info=True)

        # Polling Telegram (synchro bankroll) — toutes les 30s
        try:
            last_telegram_id = poll_telegram_bankroll(last_telegram_id)
        except Exception as e:
            logger.debug(f"Telegram polling error: {e}")

        time.sleep(30)


if __name__ == "__main__":
    main()
