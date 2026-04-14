"""
Connexion et gestion de la base de données.
"""

import os
from pathlib import Path

import yaml
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from src.database.models import Base

_engine = None
_SessionFactory = None


def _load_db_url() -> str:
    """Charge l'URL de la DB depuis settings.yaml."""
    config_path = Path(__file__).resolve().parents[2] / "config" / "settings.yaml"
    if config_path.exists():
        with open(config_path) as f:
            cfg = yaml.safe_load(f)
        url = cfg.get("database", {}).get("url", "sqlite:///data/pmu.db")
    else:
        url = "sqlite:///data/pmu.db"

    # Pour SQLite, résoudre le chemin relatif par rapport à la racine du projet
    if url.startswith("sqlite:///") and not url.startswith("sqlite:////"):
        relative_path = url.replace("sqlite:///", "")
        project_root = Path(__file__).resolve().parents[2]
        absolute_path = project_root / relative_path
        absolute_path.parent.mkdir(parents=True, exist_ok=True)
        url = f"sqlite:///{absolute_path}"

    return url


def get_engine():
    """Retourne le moteur SQLAlchemy (singleton par processus)."""
    global _engine
    if _engine is None:
        url = _load_db_url()
        # check_same_thread=False pour permettre les lectures concurrentes
        connect_args = {}
        if url.startswith("sqlite"):
            connect_args["check_same_thread"] = False
        _engine = create_engine(url, echo=False, connect_args=connect_args)
        # Activer WAL mode pour permettre les écritures concurrentes
        if url.startswith("sqlite"):
            @event.listens_for(_engine, "connect")
            def set_sqlite_pragma(dbapi_conn, connection_record):
                cursor = dbapi_conn.cursor()
                cursor.execute("PRAGMA journal_mode=WAL")
                cursor.execute("PRAGMA busy_timeout=30000")
                cursor.close()
    return _engine


def get_session_factory():
    """Retourne la factory de sessions (singleton)."""
    global _SessionFactory
    if _SessionFactory is None:
        _SessionFactory = sessionmaker(bind=get_engine())
    return _SessionFactory


def get_session() -> Session:
    """Crée et retourne une nouvelle session."""
    return get_session_factory()()


def init_db():
    """Crée toutes les tables si elles n'existent pas."""
    engine = get_engine()
    Base.metadata.create_all(engine)


def reset_engine():
    """Réinitialise l'engine et la session factory (utile pour les tests)."""
    global _engine, _SessionFactory
    if _engine:
        _engine.dispose()
    _engine = None
    _SessionFactory = None
