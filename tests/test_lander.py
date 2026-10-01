"""Tests du module `lander` : issue d'une partie, chargement du modèle, décision."""

from __future__ import annotations

import numpy as np
import pytest

from lander.agent import load_agent, load_metadata, predict
from lander.config import ACTION_LABELS, MODEL_PATH
from lander.episode import episode_outcome, load_episode, play_episode

LANDING_OBSERVATION = np.array([0.0, 1.4, 0.0, -0.5, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)


def test_episode_outcome_reads_the_last_reward():
    """L'issue se lit sur la récompense du dernier pas, pas sur le total."""
    assert episode_outcome(100) == "posé"
    assert episode_outcome(-100) == "crash"
    assert episode_outcome(0.5) == "hors délai"


@pytest.fixture(scope="module")
def model():
    """Le modèle servi ; les tests sont ignorés s'il n'a pas encore été entraîné."""
    if not MODEL_PATH.exists():
        pytest.skip(f"modèle absent : {MODEL_PATH}")
    return load_agent()


def test_metadata_describes_the_model():
    """La fiche du modèle indique l'algorithme à recharger."""
    assert load_metadata().get("algo") in ("PPO", "DQN")


def test_predict_returns_a_valid_action(model):
    """La décision est une action connue, accompagnée d'un score par action."""
    decision = predict(model, LANDING_OBSERVATION)
    assert decision["action"] in ACTION_LABELS
    assert decision["action_label"] == ACTION_LABELS[decision["action"]]
    assert len(decision["scores"]) == len(ACTION_LABELS)


def test_play_episode_is_reproducible(model):
    """À graine égale, deux parties donnent le même résultat."""
    first, _ = play_episode(model, seed=7)
    second, _ = play_episode(model, seed=7)
    assert first["total_reward"] == second["total_reward"]
    assert first["steps"] == second["steps"]
    assert first["trajectory"][0] == second["trajectory"][0]


def test_load_episode_refuses_a_path_instead_of_an_id():
    """Seul un nom de journal est accepté : l'API ne peut pas faire lire un fichier arbitraire."""
    with pytest.raises(ValueError):
        load_episode("../../etc/passwd")
