"""API REST du pilote automatique Eagle-1 : expose le module `lander` par HTTP.

Lancement :
    uv run uvicorn api.main:app --reload
Documentation interactive : http://localhost:8000/docs
"""

from __future__ import annotations

import base64
import os
from collections import Counter
from contextlib import asynccontextmanager
from statistics import mean, pstdev

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # rendu sans écran (WSL2 / serveur)
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import imageio.v3 as iio  # noqa: E402
import numpy as np  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.responses import RedirectResponse  # noqa: E402

from api.schemas import (  # noqa: E402
    EpisodeDetail,
    EpisodeRequest,
    EpisodeResponse,
    EpisodesResponse,
    EpisodeSummary,
    HealthResponse,
    PlayRequest,
    PlayResponse,
)
from lander.agent import load_agent, load_metadata, predict  # noqa: E402
from lander.config import ENV_ID, MODEL_PATH  # noqa: E402
from lander.episode import (  # noqa: E402
    load_episode,
    load_episodes,
    play_episode,
    save_episode,
)

GIF_FRAME_STEP = 3  # une image sur trois : animation plus légère
GIF_FPS = 20
SUMMARY_FIELDS = (
    "episode_id",
    "date",
    "seed",
    "total_reward",
    "steps",
    "outcome",
    "success",
    "fuel_cost",
)

served = {}  # modèle et métadonnées, chargés une seule fois au démarrage


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Charge le modèle **une seule fois**, au démarrage de l'API."""
    try:
        served["model"] = load_agent()
        served["metadata"] = load_metadata()
    except FileNotFoundError:
        served["model"] = None  # l'API démarre quand même : /health le signale
        served["metadata"] = {}
    yield
    served.clear()


app = FastAPI(
    title="Pilote automatique Eagle-1",
    description="Interface avec l'agent qui pose le module lunaire Eagle-1.",
    version="1.0.0",
    lifespan=lifespan,
)


def get_model():
    """Modèle chargé, ou erreur 503 si l'API a démarré sans modèle."""
    if served.get("model") is None:
        raise HTTPException(status_code=503, detail=f"Modèle indisponible : {MODEL_PATH}")
    return served["model"]


def score_type() -> str:
    """Nature des scores renvoyés, selon l'algorithme servi."""
    return "valeurs Q" if served.get("metadata", {}).get("algo") == "DQN" else "probabilités"


def encode_animation(frames: list[np.ndarray]) -> str:
    """Assemble les images en GIF (une sur trois, demi-résolution) encodé en base64."""
    reduced = np.stack([frame[::2, ::2] for frame in frames[::GIF_FRAME_STEP]])
    gif_bytes = iio.imwrite("<bytes>", reduced, extension=".gif", fps=GIF_FPS, loop=0)
    return base64.b64encode(gif_bytes).decode("ascii")


@app.get("/", include_in_schema=False)
def root() -> RedirectResponse:
    """Redirige vers la documentation interactive."""
    return RedirectResponse("/docs")


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """État de l'API et identité du modèle servi."""
    model_loaded = served.get("model") is not None
    metadata = served.get("metadata", {})
    return HealthResponse(
        status="ok" if model_loaded else "modèle absent",
        env_id=ENV_ID,
        model_path=str(MODEL_PATH),
        model_loaded=model_loaded,
        algo=metadata.get("algo"),
        mean_reward=metadata.get("mean_reward"),
    )


@app.post("/play", response_model=PlayResponse)
def play(request: PlayRequest) -> PlayResponse:
    """Reçoit un état et renvoie l'action choisie par le pilote automatique."""
    decision = predict(get_model(), np.array(request.observation, dtype=np.float32))
    return PlayResponse(**decision, score_type=score_type())


@app.post("/episode", response_model=EpisodeResponse)
def episode(request: EpisodeRequest) -> EpisodeResponse:
    """Joue une partie complète côté serveur et renvoie son déroulé."""
    played, frames = play_episode(get_model(), seed=request.seed, record_frames=request.render)
    if request.save:
        save_episode(played)
    return EpisodeResponse(**played, animation=encode_animation(frames) if frames else None)


@app.get("/episodes", response_model=EpisodesResponse)
def episodes() -> EpisodesResponse:
    """Parties déjà jouées et leurs agrégats : la source du tableau de bord."""
    played = load_episodes()
    rewards = [episode["total_reward"] for episode in played]
    return EpisodesResponse(
        count=len(played),
        mean_reward=round(mean(rewards), 1) if rewards else None,
        std_reward=round(pstdev(rewards), 1) if rewards else None,
        success_rate=round(sum(e["success"] for e in played) / len(played), 2) if played else None,
        outcomes=dict(Counter(episode["outcome"] for episode in played)),
        episodes=[
            EpisodeSummary(**{field: episode[field] for field in SUMMARY_FIELDS})
            for episode in played
        ],
    )


@app.get("/episodes/{episode_id}", response_model=EpisodeDetail)
def episode_detail(episode_id: str) -> EpisodeDetail:
    """Déroulé complet d'une partie journalisée : source de l'analyse des décisions de l'agent."""
    try:
        return EpisodeDetail(**load_episode(episode_id))
    except (ValueError, FileNotFoundError):
        raise HTTPException(status_code=404, detail=f"Partie inconnue : {episode_id}") from None
