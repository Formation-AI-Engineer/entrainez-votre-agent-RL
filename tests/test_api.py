"""Tests de l'API : santé, décision, validation des entrées, partie jouée."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api.main import app

LANDING_OBSERVATION = [0.0, 1.4, 0.0, -0.5, 0.0, 0.0, 0.0, 0.0]


@pytest.fixture(scope="module")
def client():
    """Un client de test : le `with` déclenche le chargement du modèle (lifespan)."""
    with TestClient(app) as test_client:
        yield test_client


def test_health_reports_loaded_model(client):
    """L'API annonce le modèle qu'elle sert."""
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["env_id"] == "LunarLander-v3"


def test_play_returns_action_and_scores(client):
    """Un état donne une action valide et un score par action."""
    response = client.post("/play", json={"observation": LANDING_OBSERVATION})
    assert response.status_code == 200
    body = response.json()
    assert body["action"] in (0, 1, 2, 3)
    assert body["action_label"]
    assert len(body["scores"]) == 4


def test_play_rejects_wrong_observation_size(client):
    """Une observation qui n'a pas 8 valeurs est refusée (422)."""
    assert client.post("/play", json={"observation": [0.0, 1.4]}).status_code == 422


def test_play_rejects_missing_observation(client):
    """Un corps de requête sans observation est refusé (422)."""
    assert client.post("/play", json={}).status_code == 422


def test_episode_plays_a_full_game(client):
    """Une partie complète renvoie un déroulé cohérent, sans être journalisée."""
    response = client.post("/episode", json={"seed": 7, "render": False, "save": False})
    assert response.status_code == 200
    body = response.json()
    assert body["outcome"] in ("posé", "crash", "hors délai")
    assert body["steps"] == len(body["trajectory"])
    assert body["animation"] is None  # render=False : pas d'images produites
    assert body["success"] == (body["total_reward"] >= 200)


def test_episodes_returns_aggregates(client):
    """Le journal des parties renvoie des agrégats cohérents."""
    body = client.get("/episodes").json()
    assert body["count"] == len(body["episodes"])
    assert sum(body["outcomes"].values()) == body["count"]


def test_episode_detail_returns_the_full_trajectory(client):
    """Une partie journalisée peut être relue avec son déroulé, via son identifiant."""
    listed = client.get("/episodes").json()["episodes"]
    if not listed:
        pytest.skip("aucune partie journalisée")
    body = client.get(f"/episodes/{listed[0]['episode_id']}").json()
    assert body["episode_id"] == listed[0]["episode_id"]
    assert body["steps"] == len(body["trajectory"])


def test_episode_detail_rejects_an_unknown_id(client):
    """Un identifiant inconnu ou malformé renvoie 404, sans lire de fichier arbitraire."""
    assert client.get("/episodes/episode_20200101-000000-000").status_code == 404
    assert client.get("/episodes/..%2F..%2Fsecret").status_code == 404
