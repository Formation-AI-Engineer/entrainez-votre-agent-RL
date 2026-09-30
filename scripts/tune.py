"""Campagne d'expériences pour l'étape 2 de la mission (optimisation des hyperparamètres).

Chaque expérience part des paramètres par défaut de Stable-Baselines3 et ne change **qu'un
seul hyperparamètre**, comme le demande l'énoncé. Les dernières expériences combinent les
réglages retenus.

Résultats : ``eval/experiments.csv`` (une ligne par expérience), journaux TensorBoard dans
``logs/``, modèles dans ``models/``.

Usage :
    uv run python scripts/tune.py                  # lance les expériences manquantes
    uv run python scripts/tune.py --only dqn_eps   # relance une expérience précise
    uv run python scripts/tune.py --force          # relance tout
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import gymnasium as gym  # noqa: E402
from stable_baselines3 import DQN, PPO  # noqa: E402
from stable_baselines3.common.env_util import make_vec_env  # noqa: E402
from stable_baselines3.common.evaluation import evaluate_policy  # noqa: E402
from stable_baselines3.common.monitor import Monitor  # noqa: E402

ENV_ID = "LunarLander-v3"
SEED = 42
PROJECT_DIR = Path(__file__).resolve().parent.parent
LOG_DIR = PROJECT_DIR / "logs"
MODELS_DIR = PROJECT_DIR / "models"
RESULTS_FILE = PROJECT_DIR / "eval" / "experiments.csv"
ALGORITHMS = {"DQN": DQN, "PPO": PPO}


@dataclass
class Experiment:
    """Une expérience : un nom, un algorithme, les hyperparamètres modifiés et un budget de pas."""

    name: str
    algo: str
    changed: str  # description lisible de ce qui change par rapport aux valeurs par défaut
    hyperparameters: dict = field(default_factory=dict)
    timesteps: int = 100_000
    n_envs: int = 1
    eval_episodes: int = 50


# Un hyperparamètre à la fois, à partir des valeurs par défaut de SB3 (DQN).
EXPERIMENTS = [
    Experiment("dqn_lr", "DQN", "learning_rate 1e-4 → 6.3e-4", {"learning_rate": 6.3e-4}),
    Experiment("dqn_buffer", "DQN", "buffer_size 1e6 → 50 000", {"buffer_size": 50_000}),
    Experiment("dqn_batch", "DQN", "batch_size 32 → 128", {"batch_size": 128}),
    Experiment(
        "dqn_target", "DQN", "target_update_interval 10 000 → 250", {"target_update_interval": 250}
    ),
    Experiment("dqn_gradsteps", "DQN", "gradient_steps 1 → -1", {"gradient_steps": -1}),
    Experiment(
        "dqn_explo", "DQN", "exploration_fraction 0.1 → 0.12", {"exploration_fraction": 0.12}
    ),
    Experiment(
        "dqn_eps", "DQN", "exploration_final_eps 0.05 → 0.1", {"exploration_final_eps": 0.1}
    ),
    Experiment(
        "dqn_net",
        "DQN",
        "net_arch [64, 64] → [256, 256]",
        {"policy_kwargs": {"net_arch": [256, 256]}},
    ),
    # Combinaison des réglages retenus, sur un budget plus large et évaluée sur 100 épisodes.
    Experiment(
        "dqn_combine",
        "DQN",
        "combinaison des réglages retenus",
        {
            "learning_rate": 6.3e-4,
            "buffer_size": 50_000,
            "batch_size": 128,
            "learning_starts": 0,
            "target_update_interval": 250,
            "train_freq": 4,
            "gradient_steps": -1,
            "exploration_fraction": 0.12,
            "exploration_final_eps": 0.1,
            "policy_kwargs": {"net_arch": [256, 256]},
        },
        timesteps=500_000,
        eval_episodes=100,
    ),
    # Comparaison : PPO avec des réglages adaptés à LunarLander (16 environnements en parallèle).
    Experiment(
        "ppo_combine",
        "PPO",
        "réglages PPO adaptés à LunarLander",
        {
            "n_steps": 1024,
            "batch_size": 64,
            "n_epochs": 4,
            "gamma": 0.999,
            "gae_lambda": 0.98,
            "ent_coef": 0.01,
        },
        timesteps=1_000_000,
        n_envs=16,
        eval_episodes=100,
    ),
]

FIELDNAMES = [
    "run",
    "algo",
    "change",
    "timesteps",
    "n_envs",
    "eval_episodes",
    "mean_reward",
    "std_reward",
    "success_rate",
    "duration_s",
    "date",
]


def already_done(name: str) -> bool:
    """Vrai si l'expérience figure déjà dans le fichier de résultats."""
    if not RESULTS_FILE.exists():
        return False
    with RESULTS_FILE.open(newline="", encoding="utf-8") as results:
        return any(row["run"] == name for row in csv.DictReader(results))


def append_result(row: dict) -> None:
    """Ajoute une ligne au journal d'expériences (en créant l'en-tête au besoin)."""
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    is_new = not RESULTS_FILE.exists()
    with RESULTS_FILE.open("a", newline="", encoding="utf-8") as results:
        writer = csv.DictWriter(results, fieldnames=FIELDNAMES)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def evaluate_agent(model, n_episodes: int) -> tuple[float, float, float]:
    """Évalue un modèle : moyenne, écart-type et part d'épisodes au-dessus de 200."""
    eval_env = Monitor(gym.make(ENV_ID))
    eval_env.reset(seed=SEED)
    rewards, _ = evaluate_policy(
        model, eval_env, n_eval_episodes=n_episodes, return_episode_rewards=True
    )
    eval_env.close()
    mean_reward = sum(rewards) / len(rewards)
    variance = sum((reward - mean_reward) ** 2 for reward in rewards) / len(rewards)
    success_rate = sum(reward >= 200 for reward in rewards) / len(rewards)
    return mean_reward, variance**0.5, success_rate


def run_experiment(experiment: Experiment) -> dict:
    """Entraîne, évalue et sauvegarde une expérience ; renvoie la ligne de résultat."""
    print(
        f"\n=== {experiment.name} · {experiment.changed} ({experiment.timesteps} pas)", flush=True
    )
    start = time.perf_counter()

    train_env = (
        make_vec_env(ENV_ID, n_envs=experiment.n_envs, seed=SEED)
        if experiment.n_envs > 1
        else ENV_ID
    )
    model = ALGORITHMS[experiment.algo](
        "MlpPolicy",
        train_env,
        verbose=0,
        seed=SEED,
        tensorboard_log=str(LOG_DIR),
        **experiment.hyperparameters,
    )
    model.learn(total_timesteps=experiment.timesteps, tb_log_name=experiment.name)
    duration = time.perf_counter() - start

    mean_reward, std_reward, success_rate = evaluate_agent(model, experiment.eval_episodes)
    model.save(MODELS_DIR / f"exp_{experiment.name}")

    row = {
        "run": experiment.name,
        "algo": experiment.algo,
        "change": experiment.changed,
        "timesteps": experiment.timesteps,
        "n_envs": experiment.n_envs,
        "eval_episodes": experiment.eval_episodes,
        "mean_reward": round(mean_reward, 1),
        "std_reward": round(std_reward, 1),
        "success_rate": round(success_rate, 2),
        "duration_s": round(duration),
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
    }
    print(
        f"--> {row['mean_reward']} ± {row['std_reward']} "
        f"({row['success_rate']:.0%} d'épisodes ≥ 200, {row['duration_s']} s)",
        flush=True,
    )
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="*", help="noms des expériences à lancer")
    parser.add_argument("--force", action="store_true", help="relancer même si déjà dans le CSV")
    args = parser.parse_args()

    selected = [e for e in EXPERIMENTS if not args.only or e.name in args.only]
    for experiment in selected:
        if not args.force and already_done(experiment.name):
            print(f"= {experiment.name} : déjà fait, ignoré", flush=True)
            continue
        append_result(run_experiment(experiment))
    print(f"\nRésultats : {RESULTS_FILE}", flush=True)


if __name__ == "__main__":
    main()
