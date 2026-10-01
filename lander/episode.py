"""Déroulé d'une partie complète jouée par l'agent, et journalisation en JSON."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3.common.base_class import BaseAlgorithm

from lander.agent import predict
from lander.config import ENV_ID, EPISODES_LOG_DIR, SOLVED_THRESHOLD

MAIN_ENGINE_COST = 0.3  # récompense retirée par pas de moteur principal
SIDE_ENGINE_COST = 0.03  # idem pour un moteur d'orientation
EPISODE_ID = re.compile(r"episode_\d{8}-\d{6}-\d{3}")  # nom de fichier = identifiant d'une partie


def episode_outcome(last_reward: float) -> str:
    """Issue de la partie, lue sur la récompense du dernier pas."""
    if last_reward == 100:
        return "posé"
    if last_reward == -100:
        return "crash"
    return "hors délai"


def play_episode(
    model: BaseAlgorithm, seed: int | None = None, record_frames: bool = False
) -> tuple[dict, list[np.ndarray]]:
    """Joue une partie complète ; renvoie son déroulé et, si demandé, ses images."""
    env = gym.make(ENV_ID, render_mode="rgb_array" if record_frames else None)
    observation, info = env.reset(seed=seed)
    frames: list[np.ndarray] = []
    steps: list[dict] = []
    total_reward, reward = 0.0, 0.0
    terminated = truncated = False

    while not (terminated or truncated):
        if record_frames:
            frames.append(env.render())
        decision = predict(model, observation)
        next_observation, reward, terminated, truncated, info = env.step(decision["action"])
        total_reward += float(reward)  # float Python : JSON ne sait pas écrire un scalaire NumPy
        steps.append(
            {
                "observation": [round(float(value), 4) for value in observation],
                "action": decision["action"],
                "scores": [round(float(score), 4) for score in decision["scores"]],
                "reward": round(float(reward), 3),
                "total_reward": round(total_reward, 3),
            }
        )
        observation = next_observation

    if record_frames:
        frames.append(env.render())  # image finale : module posé ou écrasé
    env.close()

    actions = [step["action"] for step in steps]
    side_engine_steps = actions.count(1) + actions.count(3)
    episode = {
        "seed": seed,
        "env_id": ENV_ID,
        "date": datetime.now().isoformat(timespec="seconds"),
        "total_reward": round(total_reward, 1),
        "steps": len(steps),
        "outcome": episode_outcome(float(reward)),
        "success": bool(total_reward >= SOLVED_THRESHOLD),
        "main_engine_steps": actions.count(2),
        "side_engine_steps": side_engine_steps,
        "fuel_cost": round(
            MAIN_ENGINE_COST * actions.count(2) + SIDE_ENGINE_COST * side_engine_steps, 1
        ),
        "trajectory": steps,
    }
    return episode, frames


def save_episode(episode: dict, log_dir: Path = EPISODES_LOG_DIR) -> Path:
    """Écrit la partie en JSON dans `data/episodes/` : c'est la source du tableau de bord."""
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3]
    episode_file = log_dir / f"episode_{stamp}.json"
    episode_file.write_text(json.dumps(episode, ensure_ascii=False), encoding="utf-8")
    return episode_file


def read_episode_file(episode_file: Path) -> dict:
    """Relit un journal de partie ; le nom du fichier sert d'identifiant."""
    episode = json.loads(episode_file.read_text(encoding="utf-8"))
    episode["episode_id"] = episode_file.stem
    return episode


def load_episodes(log_dir: Path = EPISODES_LOG_DIR) -> list[dict]:
    """Relit toutes les parties journalisées, de la plus ancienne à la plus récente."""
    if not log_dir.exists():
        return []
    return [
        read_episode_file(episode_file) for episode_file in sorted(log_dir.glob("episode_*.json"))
    ]


def load_episode(episode_id: str, log_dir: Path = EPISODES_LOG_DIR) -> dict:
    """Relit une partie précise, déroulé compris ; refuse tout identifiant d'une autre forme."""
    if not EPISODE_ID.fullmatch(episode_id):  # garde-fou : pas de chemin arbitraire depuis l'API
        raise ValueError(f"Identifiant de partie invalide : {episode_id}")
    episode_file = log_dir / f"{episode_id}.json"
    if not episode_file.exists():
        raise FileNotFoundError(episode_file)
    return read_episode_file(episode_file)
