# Bot PMU — Paris hippiques automatisés

Bot de paris hippiques automatisé qui analyse les courses PMU quotidiennes, sélectionne les meilleurs paris via machine learning, et envoie les signaux sur Telegram.

## Comment ça marche

### Cycle quotidien

1. **10h00** — Le bot récupère le programme PMU du jour, met à jour les cotes, lance les 3 modèles ML et sélectionne les paris. Un signal est envoyé sur Telegram.
2. **Journée** — Les paris sont joués manuellement sur l'appli PMU.
3. **22h30** — Le bot récupère les résultats (arrivées + rapports placé réels), calcule les gains/pertes, met à jour la bankroll et envoie le bilan sur Telegram.
4. **23h00** — Scraping des données du lendemain (programme, partants, historique).

### Stratégie

- **Type** : Placé (le cheval doit finir dans les 3 premiers)
- **Sélection** : Expected Value > 10%, probabilité modèle > 20%, cote entre 2 et 10
- **Limite** : 3 paris max par jour
- **Mise** : Méthode "survival" — `bankroll / 44` (survie à la pire série perdante)

### Machine Learning

Un ensemble de 3 modèles vote pour chaque cheval :
- **LightGBM** — rapide, bon sur les features catégorielles
- **XGBoost** — robuste, bon généraliste
- **CatBoost** — excelle sur les catégories natives

~45 features par cheval : forme récente, stats jockey/entraîneur, cote, discipline, distance, corde, etc.

## Installation

### Prérequis

- Python 3.11+
- Un bot Telegram (voir section Telegram)
- Accès à l'API PMU (publique, pas de clé nécessaire)

### Setup

```bash
# Cloner le repo
git clone https://github.com/thecharlot/botPMU.git
cd botPMU

# Installer les dépendances
pip install -r requirements.txt
```

### Configuration

Copier le fichier de config et l'adapter :

```bash
cp config/settings.yaml config/config.local.yaml
```

Éditer `config/config.local.yaml` :

```yaml
telegram:
  bot_token: "VOTRE_TOKEN_TELEGRAM"
  chat_id: "VOTRE_CHAT_ID"

strategy:
  name: "place_ens_ev10"
  staking: "survival"
  initial_bankroll: 50.0
```

### Données initiales

```bash
# Créer les dossiers nécessaires
mkdir -p data models logs reports

# Scraper l'historique (quelques semaines minimum)
python -m scripts.scrape_history --days 180

# Entraîner les modèles
python -m scripts.train_models
```

### Lancer le bot

```bash
# En arrière-plan
nohup python3 -m src.scheduler > logs/scheduler.log 2>&1 &

# Ou en premier plan (pour debug)
python -m src.scheduler
```

## Configuration Telegram

### 1. Créer un bot

1. Ouvrir Telegram et chercher **@BotFather**
2. Envoyer `/newbot`
3. Choisir un nom (ex: "Mon Bot PMU")
4. Choisir un username (ex: `mon_bot_pmu_bot`)
5. BotFather vous donne un **token** → le mettre dans `config.local.yaml`

### 2. Obtenir votre chat_id

1. Envoyer un message à votre bot
2. Ouvrir dans un navigateur : `https://api.telegram.org/bot<VOTRE_TOKEN>/getUpdates`
3. Chercher `"chat":{"id": XXXXXX}` → c'est votre **chat_id**

### 3. Commandes Telegram

| Commande | Description |
|----------|-------------|
| `help` | Liste des commandes disponibles |
| `recalc` | Relance le pipeline du matin (utile si les cotes ont changé) |
| `br` ou `br XX` | Affiche la bankroll / corrige manuellement la bankroll à XX€ |

## Structure du projet

```
pmu-bot/
├── src/
│   ├── scheduler.py          # Orchestrateur principal (daemon)
│   ├── scraping/
│   │   ├── pmu_api.py        # Client API PMU TurfInfo
│   │   └── scraper.py        # Scraping programme + résultats
│   ├── features/
│   │   └── builder.py        # Construction des features ML
│   ├── model/
│   │   └── trainer.py        # Entraînement LGB/XGB/CatBoost
│   └── strategy/
│       ├── value_betting.py   # Stratégies de sélection (EV, value, etc.)
│       ├── kelly.py           # Méthodes de mise (survival, Kelly, fixe)
│       └── backtest.py        # Moteur de backtest walk-forward
├── config/
│   ├── settings.yaml          # Config par défaut
│   └── config.local.yaml      # Config locale (secrets, ignoré par git)
├── data/                      # BDD SQLite + CSV (ignoré par git)
├── models/                    # Modèles entraînés (ignoré par git)
├── scripts/                   # Scripts utilitaires
├── logs/                      # Logs (ignoré par git)
└── reports/                   # Rapports quotidiens (ignoré par git)
```

## Backtest

Pour tester une stratégie sur l'historique :

```bash
python -m scripts.optimize_strategy
```

Le backtest walk-forward ré-entraîne le modèle tous les 2 mois pour éviter l'overfitting. Un ROI positif sur 70%+ des folds = stratégie robuste.

## API PMU

Le bot utilise l'API publique PMU TurfInfo :
- `offline.turfinfo.api.pmu.fr` — programme, partants, pronostics
- `online.turfinfo.api.pmu.fr` — cotes en direct, résultats

Les rapports utilisent `?specialisation=INTERNET` pour obtenir les cotes PMU.fr (pas les points de vente).

## Avertissement

Ce bot est un projet expérimental à but éducatif. Les paris hippiques comportent un risque de perte. Ne misez que ce que vous pouvez vous permettre de perdre.
