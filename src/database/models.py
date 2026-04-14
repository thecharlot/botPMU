"""
Modèles SQLAlchemy pour la base de données PMU.

Tables :
- Reunion  : réunion hippique (lieu, date, numéro)
- Course   : course au sein d'une réunion
- Participant : cheval engagé dans une course (+ jockey, entraîneur, cotes, résultat)
- Rapport  : rapports définitifs (gagnant, placé, couplé, trio, quarté, quinté)
"""

from datetime import date, datetime

from sqlalchemy import (
    Boolean,
    Column,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, relationship


class Base(DeclarativeBase):
    pass


# ──────────────────────────────────────────────
# Réunion
# ──────────────────────────────────────────────
class Reunion(Base):
    __tablename__ = "reunions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    date_reunion = Column(Date, nullable=False, index=True)
    num_officiel = Column(Integer, nullable=False)  # R1, R2 …
    num_externe = Column(Integer)
    nature = Column(String(50))  # Trot, Plat, Obstacle …
    hippodrome_code = Column(String(20))
    hippodrome_nom = Column(String(120))
    pays_code = Column(String(10))

    courses = relationship("Course", back_populates="reunion", cascade="all, delete-orphan")

    __table_args__ = (
        UniqueConstraint("date_reunion", "num_officiel", name="uq_reunion_date_num"),
    )

    def __repr__(self):
        return f"<Reunion {self.date_reunion} R{self.num_officiel} {self.hippodrome_nom}>"


# ──────────────────────────────────────────────
# Course
# ──────────────────────────────────────────────
class Course(Base):
    __tablename__ = "courses"

    id = Column(Integer, primary_key=True, autoincrement=True)
    reunion_id = Column(Integer, ForeignKey("reunions.id"), nullable=False, index=True)

    num_ordre = Column(Integer, nullable=False)  # numéro dans la réunion
    num_externe = Column(Integer, nullable=False)  # C1, C2 …
    libelle = Column(String(250))
    heure_depart = Column(DateTime)
    distance = Column(Integer)  # en mètres
    discipline = Column(String(30))  # PLAT, TROT_ATTELE, TROT_MONTE, OBSTACLE …
    specialite = Column(String(30))
    type_piste = Column(String(30))  # herbe, sable, PSF …
    corde = Column(String(30))  # CORDE_A_GAUCHE, CORDE_A_DROITE
    etat_terrain = Column(String(50))  # penetrometre libellé
    penetrometre_valeur = Column(Float)
    condition_age = Column(String(50))
    condition_sexe = Column(String(50))
    nombre_partants = Column(Integer)
    montant_prix = Column(Float)  # allocation totale
    montant_1er = Column(Float)
    statut = Column(String(30))  # ARRIVEE_DEFINITIVE, PROGRAMME, …
    ordre_arrivee = Column(String(100))  # "3-7-1-12-5" par ex.
    is_arrivee_definitive = Column(Boolean, default=False)

    reunion = relationship("Reunion", back_populates="courses")
    participants = relationship("Participant", back_populates="course", cascade="all, delete-orphan")
    rapports = relationship("Rapport", back_populates="course", cascade="all, delete-orphan")

    __table_args__ = (
        UniqueConstraint("reunion_id", "num_externe", name="uq_course_reunion_num"),
    )

    def __repr__(self):
        return f"<Course R?C{self.num_externe} {self.libelle}>"


# ──────────────────────────────────────────────
# Participant (cheval dans une course)
# ──────────────────────────────────────────────
class Participant(Base):
    __tablename__ = "participants"

    id = Column(Integer, primary_key=True, autoincrement=True)
    course_id = Column(Integer, ForeignKey("courses.id"), nullable=False, index=True)

    # --- Identité cheval ---
    num_pmu = Column(Integer, nullable=False)  # numéro de dossard
    nom = Column(String(100), nullable=False, index=True)
    age = Column(Integer)
    sexe = Column(String(20))  # MALES, FEMELLES, HONGRES
    race = Column(String(30))  # PUR-SANG, TROTTEUR …
    pays = Column(String(30))
    robe = Column(String(30))

    # --- Origines ---
    nom_pere = Column(String(100))
    nom_mere = Column(String(100))
    nom_pere_mere = Column(String(100))

    # --- Connections ---
    jockey = Column(String(100), index=True)
    entraineur = Column(String(100), index=True)
    proprietaire = Column(String(100))

    # --- Course ---
    statut = Column(String(30))  # PARTANT, NON_PARTANT
    place_corde = Column(Integer)  # position au départ
    handicap_poids = Column(Float)  # poids porté (en kg, converti depuis hectogrammes)
    handicap_valeur = Column(Float)
    oeilleres = Column(String(50))

    # --- Historique / forme ---
    musique = Column(String(200))  # ex: "1p2a3s4p…"
    nombre_courses = Column(Integer)
    nombre_victoires = Column(Integer)
    nombre_places = Column(Integer)
    nombre_places_second = Column(Integer)
    nombre_places_troisieme = Column(Integer)

    # --- Gains (en euros, convertis depuis centimes) ---
    gains_carriere = Column(Float)
    gains_victoires = Column(Float)
    gains_place = Column(Float)
    gains_annee_en_cours = Column(Float)
    gains_annee_precedente = Column(Float)

    # --- Cotes ---
    cote_probable = Column(Float)  # dernierRapportReference
    cote_direct = Column(Float)  # dernierRapportDirect
    est_favori = Column(Boolean, default=False)

    # --- Résultat ---
    ordre_arrivee = Column(Integer)  # position à l'arrivée (1, 2, 3 … ou null si non classé)
    distance_precedent = Column(String(50))  # écart avec le précédent (ex: "2 L")

    # --- Indicateurs ---
    est_inedit = Column(Boolean, default=False)  # premier départ
    jument_pleine = Column(Boolean, default=False)

    course = relationship("Course", back_populates="participants")

    __table_args__ = (
        UniqueConstraint("course_id", "num_pmu", name="uq_participant_course_num"),
    )

    def __repr__(self):
        return f"<Participant N°{self.num_pmu} {self.nom}>"


# ──────────────────────────────────────────────
# Rapports définitifs
# ──────────────────────────────────────────────
class Rapport(Base):
    __tablename__ = "rapports"

    id = Column(Integer, primary_key=True, autoincrement=True)
    course_id = Column(Integer, ForeignKey("courses.id"), nullable=False, index=True)

    type_pari = Column(String(50), nullable=False)  # SIMPLE_GAGNANT, SIMPLE_PLACE, COUPLE_ORDRE, …
    combinaison = Column(String(100))  # ex: "3" ou "3-7" ou "3-7-1-12-5"
    rapport = Column(Float)  # montant pour 1€ misé

    course = relationship("Course", back_populates="rapports")

    __table_args__ = (
        UniqueConstraint("course_id", "type_pari", "combinaison", name="uq_rapport"),
    )

    def __repr__(self):
        return f"<Rapport {self.type_pari} {self.combinaison} = {self.rapport}€>"


# ──────────────────────────────────────────────
# Table de suivi du scraping
# ──────────────────────────────────────────────
class ScrapingLog(Base):
    __tablename__ = "scraping_log"

    id = Column(Integer, primary_key=True, autoincrement=True)
    date_scraped = Column(Date, nullable=False, unique=True, index=True)
    nb_reunions = Column(Integer, default=0)
    nb_courses = Column(Integer, default=0)
    nb_participants = Column(Integer, default=0)
    status = Column(String(20), default="OK")  # OK, NO_RACES, ERROR
    error_message = Column(Text)
    scraped_at = Column(DateTime, default=datetime.utcnow)

    def __repr__(self):
        return f"<ScrapingLog {self.date_scraped} {self.status}>"
