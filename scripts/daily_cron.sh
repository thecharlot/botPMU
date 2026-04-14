#!/bin/bash
# ============================================================
# PMU Bot — Script quotidien (à lancer via cron)
#
# Installation cron (exécution chaque soir à 21h) :
#   crontab -e
#   Ajouter la ligne :
#   0 21 * * * /config/bot_PMU/pmu-bot/scripts/daily_cron.sh >> /config/bot_PMU/pmu-bot/logs/cron.log 2>&1
#
# ============================================================

set -e

# Répertoire du projet
PROJECT_DIR="/config/bot_PMU/pmu-bot"
cd "$PROJECT_DIR"

echo "=== $(date) — Lancement du pipeline quotidien ==="

# 1. Mettre à jour les résultats du jour (cotes finales, arrivées)
echo "--- MAJ résultats du jour ---"
python -m src.main update-results

# 2. Pipeline quotidien : fetch programme demain + prédictions + rapport
echo "--- Pipeline quotidien ---"
python -m src.main daily

echo "=== $(date) — Pipeline terminé ==="
