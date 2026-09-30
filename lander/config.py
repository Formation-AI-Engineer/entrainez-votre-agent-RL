"""Configuration du pilote automatique, lue dans l'environnement (voir `.env.example`)."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

ENV_ID = os.getenv("ENV_ID", "LunarLander-v3")
MODEL_PATH = Path(os.getenv("MODEL_PATH", PROJECT_DIR / "models" / "best_model.zip"))
EPISODES_LOG_DIR = Path(os.getenv("EPISODES_LOG_DIR", PROJECT_DIR / "data" / "episodes"))
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

SOLVED_THRESHOLD = 200.0  # seuil d'un atterrissage réussi, propre à LunarLander
ACTION_LABELS = {
    0: "ne rien faire",
    1: "moteur d'orientation gauche",
    2: "moteur principal",
    3: "moteur d'orientation droit",
}
OBSERVATION_LABELS = [
    "position_x",
    "position_y",
    "vitesse_x",
    "vitesse_y",
    "angle",
    "vitesse_angulaire",
    "contact_jambe_gauche",
    "contact_jambe_droite",
]
