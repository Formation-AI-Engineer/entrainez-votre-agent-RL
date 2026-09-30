"""Chargement de l'agent entraîné et choix d'une action à partir d'une observation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.base_class import BaseAlgorithm

from lander.config import ACTION_LABELS, MODEL_PATH

ALGORITHMS = {"DQN": DQN, "PPO": PPO}


def load_metadata(model_path: Path = MODEL_PATH) -> dict:
    """Lit la fiche du modèle (`best_model.json`) posée à côté de l'archive."""
    metadata_file = model_path.with_suffix(".json")
    if not metadata_file.exists():
        return {"algo": "PPO", "env_id": "LunarLander-v3"}
    return json.loads(metadata_file.read_text(encoding="utf-8"))


def load_agent(model_path: Path = MODEL_PATH) -> BaseAlgorithm:
    """Charge le modèle sauvegardé ; l'algorithme est lu dans sa fiche de métadonnées."""
    if not model_path.exists():
        raise FileNotFoundError(f"Modèle introuvable : {model_path}")
    algo_name = load_metadata(model_path).get("algo", "PPO")
    return ALGORITHMS[algo_name].load(model_path, device="cpu")


def action_scores(model: BaseAlgorithm, observation: np.ndarray) -> list[float]:
    """Score de chaque action : probabilités pour PPO, valeurs Q pour DQN.

    Sert au tableau de bord, qui montre *pourquoi* l'agent choisit une action.
    """
    observation_tensor = torch.as_tensor(observation, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        if isinstance(model, DQN):
            return model.q_net(observation_tensor)[0].tolist()
        distribution = model.policy.get_distribution(observation_tensor)
        return distribution.distribution.probs[0].tolist()


def predict(model: BaseAlgorithm, observation: np.ndarray) -> dict:
    """Choisit l'action (toujours la meilleure, sans exploration) et renvoie son détail."""
    observation = np.asarray(observation, dtype=np.float32)
    action, _ = model.predict(observation, deterministic=True)
    action = int(action)
    return {
        "action": action,
        "action_label": ACTION_LABELS[action],
        "scores": action_scores(model, observation),
    }
