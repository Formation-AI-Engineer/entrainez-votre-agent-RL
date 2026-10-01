"""Schémas Pydantic : forme des requêtes et des réponses de l'API."""

from __future__ import annotations

from pydantic import BaseModel, Field

OBSERVATION_SIZE = 8


class PlayRequest(BaseModel):
    """Un état de LunarLander : les 8 valeurs observées."""

    observation: list[float] = Field(
        min_length=OBSERVATION_SIZE,
        max_length=OBSERVATION_SIZE,
        description="position x, position y, vitesse x, vitesse y, angle, vitesse angulaire, "
        "contact jambe gauche, contact jambe droite",
        examples=[[0.0, 1.4, 0.0, -0.5, 0.0, 0.0, 0.0, 0.0]],
    )


class PlayResponse(BaseModel):
    """L'action choisie par le pilote automatique, et le détail de sa décision."""

    action: int = Field(description="0 rien, 1 moteur gauche, 2 moteur principal, 3 moteur droit")
    action_label: str
    scores: list[float] = Field(description="score de chacune des 4 actions")
    score_type: str = Field(description="« probabilités » (PPO) ou « valeurs Q » (DQN)")


class EpisodeRequest(BaseModel):
    """Paramètres d'une partie jouée côté serveur."""

    seed: int | None = Field(
        default=None, description="graine ; None = partie différente à chaque fois"
    )
    render: bool = Field(default=False, description="produire l'animation GIF de la partie")
    save: bool = Field(default=True, description="journaliser la partie pour le tableau de bord")


class EpisodeStep(BaseModel):
    """Un pas de temps : ce que l'agent a vu, décidé et obtenu."""

    observation: list[float]
    action: int
    scores: list[float]
    reward: float
    total_reward: float


class EpisodeResponse(BaseModel):
    """Le bilan d'une partie complète."""

    seed: int | None
    total_reward: float
    steps: int
    outcome: str = Field(description="posé, crash ou hors délai")
    success: bool = Field(description="récompense totale ≥ 200")
    main_engine_steps: int
    side_engine_steps: int
    fuel_cost: float
    trajectory: list[EpisodeStep]
    animation: str | None = Field(default=None, description="animation GIF encodée en base64")


class EpisodeDetail(EpisodeResponse):
    """Une partie journalisée relue dans son journal : déroulé complet, sans animation."""

    episode_id: str
    date: str


class EpisodeSummary(BaseModel):
    """Résumé d'une partie journalisée, sans son déroulé détaillé."""

    episode_id: str = Field(description="identifiant de la partie (nom de son journal)")
    date: str
    seed: int | None
    total_reward: float
    steps: int
    outcome: str
    success: bool
    fuel_cost: float


class EpisodesResponse(BaseModel):
    """Les parties déjà jouées et leurs agrégats, pour le tableau de bord."""

    count: int
    mean_reward: float | None
    std_reward: float | None
    success_rate: float | None
    outcomes: dict[str, int]
    episodes: list[EpisodeSummary]


class HealthResponse(BaseModel):
    """État de l'API et identité du modèle servi."""

    status: str
    env_id: str
    model_path: str
    model_loaded: bool
    algo: str | None = None
    mean_reward: float | None = None
