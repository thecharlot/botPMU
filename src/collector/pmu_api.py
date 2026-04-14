"""
Client API PMU — accès aux endpoints JSON publics de turfinfo.

Endpoints utilisés :
- Programme du jour  : GET /programme/{DDMMYYYY}
- Détails course     : GET /programme/{DDMMYYYY}/R{x}/C{y}
- Participants       : GET /programme/{DDMMYYYY}/R{x}/C{y}/participants
- Rapports définitifs: GET /programme/{DDMMYYYY}/R{x}/C{y}/rapports-definitifs

Toutes les requêtes respectent un rate limiting configurable.
"""

import logging
import time
from datetime import date, datetime
from pathlib import Path
from typing import Any

import requests
import yaml

logger = logging.getLogger(__name__)


def _load_api_config() -> dict:
    """Charge la configuration API depuis settings.yaml."""
    config_path = Path(__file__).resolve().parents[2] / "config" / "settings.yaml"
    default = {
        "base_url_offline": "https://offline.turfinfo.api.pmu.fr/rest/client/7",
        "base_url_online": "https://online.turfinfo.api.pmu.fr/rest/client/1",
        "rate_limit_seconds": 1.5,
        "max_retries": 3,
        "retry_backoff": 2.0,
        "timeout": 30,
    }
    if config_path.exists():
        with open(config_path) as f:
            cfg = yaml.safe_load(f)
        return {**default, **cfg.get("api", {})}
    return default


class PMUClient:
    """Client HTTP pour l'API PMU avec rate limiting adaptatif et retry."""

    # Bornes du rate limiting adaptatif
    RATE_LIMIT_MIN = 0.3
    RATE_LIMIT_MAX = 10.0

    def __init__(self, config: dict | None = None):
        self.config = config or _load_api_config()
        self.base_offline = self.config["base_url_offline"].rstrip("/")
        self.base_online = self.config["base_url_online"].rstrip("/")
        self.rate_limit = float(self.config["rate_limit_seconds"])
        self._initial_rate_limit = self.rate_limit
        self.max_retries = int(self.config["max_retries"])
        self.backoff = float(self.config["retry_backoff"])
        self.timeout = int(self.config["timeout"])
        self._last_request_time = 0.0
        self._consecutive_ok = 0  # compteur de succès consécutifs
        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": "PMU-Bot/1.0",
            "Accept": "application/json",
        })

    # ─── Rate limiting adaptatif ─────────────────
    def _wait_rate_limit(self):
        elapsed = time.time() - self._last_request_time
        if elapsed < self.rate_limit:
            time.sleep(self.rate_limit - elapsed)

    def _on_throttled(self):
        """Appelé sur 429 : double le délai entre requêtes."""
        old = self.rate_limit
        self.rate_limit = min(self.rate_limit * 2, self.RATE_LIMIT_MAX)
        self._consecutive_ok = 0
        logger.warning(f"429 reçu — rate limit augmenté : {old:.1f}s → {self.rate_limit:.1f}s")

    def _on_success(self):
        """Appelé sur 200/204/404 : après 50 succès consécutifs, réduit le délai."""
        self._consecutive_ok += 1
        if self._consecutive_ok >= 50 and self.rate_limit > self._initial_rate_limit:
            old = self.rate_limit
            self.rate_limit = max(self.rate_limit * 0.75, self._initial_rate_limit)
            self._consecutive_ok = 0
            logger.info(f"50 succès consécutifs — rate limit réduit : {old:.1f}s → {self.rate_limit:.1f}s")

    # ─── Requête générique avec retry ────────────
    def _get(self, url: str) -> dict | None:
        """GET avec rate limiting adaptatif et retry exponentiel."""
        for attempt in range(1, self.max_retries + 1):
            self._wait_rate_limit()
            try:
                logger.debug(f"GET {url} (tentative {attempt})")
                resp = self.session.get(url, timeout=self.timeout)
                self._last_request_time = time.time()

                if resp.status_code == 200:
                    self._on_success()
                    return resp.json()
                elif resp.status_code in (204, 404):
                    self._on_success()
                    logger.debug(f"{resp.status_code} pour {url} — pas de données")
                    return None
                elif resp.status_code == 429:
                    self._on_throttled()
                    # Attente plus longue avant retry
                    wait = self.rate_limit * 2
                    logger.info(f"Pause de {wait:.0f}s avant retry…")
                    time.sleep(wait)
                    continue
                else:
                    logger.warning(f"HTTP {resp.status_code} pour {url}")
            except requests.RequestException as e:
                logger.warning(f"Erreur réseau (tentative {attempt}): {e}")

            if attempt < self.max_retries:
                wait = self.backoff ** attempt
                logger.info(f"Retry dans {wait:.1f}s…")
                time.sleep(wait)

        logger.error(f"Échec après {self.max_retries} tentatives : {url}")
        return None

    # ─── Formatage date ──────────────────────────
    @staticmethod
    def _format_date(d: date) -> str:
        """Convertit une date en format DDMMYYYY attendu par l'API."""
        return d.strftime("%d%m%Y")

    # ─── Endpoints ───────────────────────────────

    def get_programme(self, d: date) -> dict | None:
        """
        Récupère le programme complet d'une journée.
        Retourne le dict du programme ou None si pas de courses.
        """
        url = f"{self.base_offline}/programme/{self._format_date(d)}"
        data = self._get(url)
        if data and "programme" in data:
            return data["programme"]
        return data

    def get_course(self, d: date, num_reunion: int, num_course: int) -> dict | None:
        """
        Récupère les détails d'une course spécifique.
        """
        url = (
            f"{self.base_offline}/programme/{self._format_date(d)}"
            f"/R{num_reunion}/C{num_course}"
        )
        return self._get(url)

    def get_participants(self, d: date, num_reunion: int, num_course: int) -> list | None:
        """
        Récupère la liste des participants d'une course.
        Retourne la liste des participants ou None.
        """
        url = (
            f"{self.base_offline}/programme/{self._format_date(d)}"
            f"/R{num_reunion}/C{num_course}/participants"
        )
        data = self._get(url)
        if data and "participants" in data:
            return data["participants"]
        return None

    def get_rapports_definitifs(self, d: date, num_reunion: int, num_course: int) -> dict | None:
        """
        Récupère les rapports définitifs (cotes finales, résultats).
        Utilise l'endpoint 'online' (rapports dispo après la course).
        specialisation=INTERNET → rapports du pool e-paris (PMU.fr),
        pas du réseau physique (PDV).
        """
        url = (
            f"{self.base_online}/programme/{self._format_date(d)}"
            f"/R{num_reunion}/C{num_course}/rapports-definitifs"
            f"?specialisation=INTERNET"
        )
        return self._get(url)

    # ─── Helpers haut niveau ─────────────────────

    def get_reunions(self, d: date) -> list:
        """Retourne la liste des réunions pour une date donnée."""
        programme = self.get_programme(d)
        if programme and "reunions" in programme:
            return programme["reunions"]
        return []

    def get_courses_for_reunion(self, reunion: dict) -> list:
        """Extrait la liste des courses d'une réunion."""
        return reunion.get("courses", [])
