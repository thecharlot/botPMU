"""
Gestion des mises.

Trois méthodes :
- Mise fixe (baseline simple)
- Kelly Criterion (mise proportionnelle à l'avantage estimé)
- Mise proportionnelle au bankroll
"""

import logging

logger = logging.getLogger(__name__)


def stake_fixed(
    bankroll: float,
    pred_proba: float,
    cote: float,
    amount: float = 2.0,
    **kwargs,
) -> float:
    """
    Mise fixe — toujours le même montant.
    Simple, prévisible, bon pour commencer.
    """
    return min(amount, bankroll)


def stake_kelly(
    bankroll: float,
    pred_proba: float,
    cote: float,
    fraction: float = 0.25,
    max_bet_pct: float = 0.05,
    min_bet: float = 1.0,
    **kwargs,
) -> float:
    """
    Kelly Criterion — mise proportionnelle à l'avantage.

    Formule : f* = (p × b - q) / b
    Où :
      p = probabilité estimée de gagner
      b = cote nette (cote - 1)
      q = 1 - p

    On utilise un fraction-Kelly (ex: quart-Kelly) pour être prudent.
    Le Kelly pur est trop agressif (variance énorme).

    Exemple :
      proba = 30%, cote = 5.0
      b = 4.0, q = 0.70
      f* = (0.30 × 4.0 - 0.70) / 4.0 = 0.125 = 12.5% du bankroll
      Quart-Kelly : 12.5% × 0.25 = 3.1% du bankroll
      Sur 1000€ de bankroll → mise de 31€
    """
    if cote <= 1 or pred_proba <= 0 or bankroll <= 0:
        return 0.0

    b = cote - 1  # cote nette
    q = 1 - pred_proba

    # Formule de Kelly
    kelly_fraction = (pred_proba * b - q) / b

    # Si Kelly est négatif, on ne parie pas (pas d'avantage)
    if kelly_fraction <= 0:
        return 0.0

    # Appliquer le fraction-Kelly (prudence)
    adjusted = kelly_fraction * fraction

    # Calculer la mise
    bet = bankroll * adjusted

    # Plafonner à max_bet_pct du bankroll
    max_bet = bankroll * max_bet_pct
    bet = min(bet, max_bet)

    # Minimum de mise
    bet = max(bet, min_bet)

    # Ne pas dépasser le bankroll
    bet = min(bet, bankroll)

    return round(bet, 2)


def stake_proportional(
    bankroll: float,
    pred_proba: float,
    cote: float,
    base_pct: float = 0.02,
    max_bet_pct: float = 0.05,
    min_bet: float = 1.0,
    **kwargs,
) -> float:
    """
    Mise proportionnelle au bankroll.
    Toujours X% du bankroll actuel.
    Simple mais s'adapte aux gains/pertes.
    """
    bet = bankroll * base_pct
    max_bet = bankroll * max_bet_pct
    bet = min(bet, max_bet)
    bet = max(bet, min_bet)
    bet = min(bet, bankroll)
    return round(bet, 2)


def stake_survival(
    bankroll: float,
    pred_proba: float,
    cote: float,
    worst_streak: int = 29,
    safety: float = 1.5,
    min_bet: float = 1.0,
    **kwargs,
) -> float:
    """
    Mise adaptative basée sur la survie à la pire série perdante.

    Principe : bankroll / (pire_série × marge_sécurité)
    Avec win rate 23.5%, la pire série attendue est ~29 paris.
    Marge 50% → diviseur = 44.

    Système de cliquet : la mise ne redescend jamais en dessous
    du palier atteint (stake_floor dans bankroll.json).
    Quand la mise calculée dépasse le palier, on met à jour le palier.

    Exemples (diviseur 44) :
      Bankroll 50€  → mise 1€
      Bankroll 100€ → mise 2€
      Bankroll 200€ → mise 5€
      Bankroll 500€ → mise 11€
    """
    if bankroll <= 0:
        return 0.0

    divisor = round(worst_streak * safety)
    bet = bankroll / divisor
    bet = max(bet, min_bet)
    bet = min(bet, bankroll)
    bet = round(bet)

    # Cliquet : ne jamais descendre en dessous du palier atteint
    import json
    from pathlib import Path
    br_path = Path(__file__).resolve().parents[2] / "data" / "bankroll.json"
    try:
        with open(br_path) as f:
            br_data = json.load(f)
        floor = br_data.get("stake_floor", 1)
        if bet > floor:
            br_data["stake_floor"] = bet
            with open(br_path, "w") as f:
                json.dump(br_data, f, indent=2, ensure_ascii=False)
        bet = max(bet, floor)
    except Exception:
        pass

    return bet


# Registre des méthodes de mise
STAKING_METHODS = {
    "fixed": stake_fixed,
    "kelly": stake_kelly,
    "proportional": stake_proportional,
    "survival": stake_survival,
}
