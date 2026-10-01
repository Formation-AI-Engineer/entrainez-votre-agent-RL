"""Vidéo du livrable 2 : enchaîne des atterrissages réussis du pilote automatique.

Chaque partie est jouée par le modèle livré (``models/best_model.zip``) ; seules les parties
réussies (récompense totale ≥ 200) sont retenues, et on empile leurs images jusqu'à atteindre
la durée minimale demandée. LunarLander rend 50 images par seconde et une partie réussie dure
environ 7 s : s'arrêter à 20 s donne une vidéo de 20 à 30 s, comme le demande le livrable.

Usage :
    uv run python scripts/record_video.py            # → videos/eagle1_landings.mp4
    uv run python scripts/record_video.py --min-seconds 25
    uv run python scripts/record_video.py --output videos/demo.mp4
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")  # rendu sans écran (WSL2 / serveur)
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import imageio.v3 as iio  # noqa: E402
import numpy as np  # noqa: E402

from lander.agent import load_agent  # noqa: E402
from lander.config import PROJECT_DIR  # noqa: E402
from lander.episode import play_episode  # noqa: E402

FPS = 50  # cadence de rendu de LunarLander (env.metadata["render_fps"])
HOLD_FRAMES = 25  # demi-seconde d'arrêt sur l'image finale, pour voir le module posé
MACRO_BLOCK = 8  # les images font 600 × 400 : évite le redimensionnement imposé par ffmpeg
DEFAULT_OUTPUT = PROJECT_DIR / "videos" / "eagle1_landings.mp4"


def record_landings(model, min_seconds: float, max_attempts: int) -> tuple[list, list[dict]]:
    """Joue des parties et retient les images des seules réussites, jusqu'à la durée visée."""
    min_frames = int(min_seconds * FPS)
    frames: list[np.ndarray] = []
    kept: list[dict] = []

    for seed in range(max_attempts):
        episode, episode_frames = play_episode(model, seed=seed, record_frames=True)
        status = "retenue" if episode["success"] else "écartée"
        print(
            f"  graine {seed:>2} : {episode['outcome']:<10} {episode['total_reward']:>7.1f} points"
            f"  {episode['steps']:>3} pas  → {status}"
        )
        if not episode["success"]:
            continue
        frames.extend(episode_frames)
        frames.extend([episode_frames[-1]] * HOLD_FRAMES)  # arrêt sur l'atterrissage
        kept.append(episode)
        if len(frames) >= min_frames:  # la partie en cours n'est jamais coupée en vol
            break

    return frames, kept


def main() -> None:
    """Enregistre la vidéo du livrable 2 et affiche le bilan des parties retenues."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--min-seconds", type=float, default=20.0, help="durée minimale de la vidéo"
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="fichier mp4 produit")
    parser.add_argument("--max-attempts", type=int, default=20, help="parties jouées au maximum")
    args = parser.parse_args()

    model = load_agent()
    print(f"Parties jouées (modèle : {model.__class__.__name__}) :")
    frames, kept = record_landings(model, args.min_seconds, args.max_attempts)
    if not kept:
        raise SystemExit("Aucun atterrissage réussi : vidéo non produite.")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(args.output, np.stack(frames), fps=FPS, macro_block_size=MACRO_BLOCK)

    rewards = [episode["total_reward"] for episode in kept]
    print(
        f"\n{args.output} : {len(kept)} atterrissages, {len(frames) / FPS:.1f} s, "
        f"{args.output.stat().st_size / 1e6:.1f} Mo\n"
        f"Récompenses : {', '.join(f'{reward:.1f}' for reward in rewards)}"
    )


if __name__ == "__main__":
    main()
