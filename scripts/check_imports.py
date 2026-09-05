"""Vérifie les imports clés et les environnements du projet (étape 0).

Usage : ``uv run python scripts/check_imports.py`` (exit 0 si tout est OK).
"""

from __future__ import annotations

import importlib
import os
import sys

# Rendu pygame sans écran (WSL2 / serveur / CI).
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

ENV_IDS = ["CartPole-v1", "FrozenLake-v1", "LunarLander-v3"]
PACKAGES = [
    ("gymnasium", "gymnasium"),
    ("stable_baselines3", "stable_baselines3"),
    ("torch", "torch"),
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("matplotlib", "matplotlib"),
    ("tensorboard", "tensorboard"),
    ("pygame", "pygame"),
    ("moviepy", "moviepy"),
    ("fastapi", "fastapi"),
    ("pydantic", "pydantic"),
]


def check_packages() -> bool:
    ok = True
    for label, module in PACKAGES:
        try:
            mod = importlib.import_module(module)
            version = getattr(mod, "__version__", "?")
            print(f"  OK  {label:<20} {version}")
        except Exception as exc:  # noqa: BLE001 - on veut tout lister
            ok = False
            print(f"  KO  {label:<20} {exc}")
    return ok


def check_envs() -> bool:
    import gymnasium as gym
    import numpy as np

    ok = True
    for env_id in ENV_IDS:
        try:
            env = gym.make(env_id, render_mode="rgb_array")
            obs, _ = env.reset(seed=0)
            frame = env.render()
            action = env.action_space.sample()
            step_out = env.step(action)
            assert len(step_out) == 5, "env.step doit renvoyer 5 valeurs (API Gymnasium 1.x)"
            env.close()
            frame_shape = None if frame is None else np.asarray(frame).shape
            print(
                f"  OK  {env_id:<16} obs={env.observation_space}  act={env.action_space}"
                f"  frame={frame_shape}"
            )
        except Exception as exc:  # noqa: BLE001
            ok = False
            print(f"  KO  {env_id:<16} {exc}")
    return ok


def check_sb3() -> bool:
    try:
        import gymnasium as gym
        from stable_baselines3 import DQN, PPO  # noqa: F401
        from stable_baselines3.common.evaluation import evaluate_policy

        env = gym.make("CartPole-v1")
        model = DQN("MlpPolicy", env, verbose=0, seed=0)
        model.learn(total_timesteps=200)
        mean_reward, std_reward = evaluate_policy(model, env, n_eval_episodes=2)
        env.close()
        print(f"  OK  DQN SB3 (200 pas CartPole) mean={mean_reward:.1f} std={std_reward:.1f}")
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"  KO  stable-baselines3 : {exc}")
        return False


def check_video() -> bool:
    import tempfile
    from pathlib import Path

    try:
        import gymnasium as gym
        from gymnasium.wrappers import RecordVideo

        with tempfile.TemporaryDirectory() as tmp:
            env = gym.make("CartPole-v1", render_mode="rgb_array")
            env = RecordVideo(
                env, video_folder=tmp, episode_trigger=lambda e: True, disable_logger=True
            )
            env.reset(seed=0)
            done = False
            while not done:
                _, _, terminated, truncated, _ = env.step(env.action_space.sample())
                done = terminated or truncated
            env.close()
            videos = list(Path(tmp).glob("*.mp4"))
            assert videos, "aucun .mp4 produit par RecordVideo"
            print(f"  OK  RecordVideo -> {videos[0].name} ({videos[0].stat().st_size} octets)")
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"  KO  RecordVideo : {exc}")
        return False


def main() -> int:
    print(f"Python {sys.version.split()[0]}")
    print("\n[1/4] Paquets")
    ok = check_packages()
    print("\n[2/4] Environnements Gymnasium (reset / step / render)")
    ok &= check_envs()
    print("\n[3/4] Stable-Baselines3 (DQN + evaluate_policy)")
    ok &= check_sb3()
    print("\n[4/4] Enregistrement vidéo (RecordVideo + moviepy)")
    ok &= check_video()
    print("\nRÉSULTAT :", "OK" if ok else "ÉCHEC")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
