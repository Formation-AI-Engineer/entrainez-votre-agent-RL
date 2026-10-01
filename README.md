# Eagle-1 — Pilote automatique RL pour atterrisseur lunaire (AstroDynamics)

Projet 11 du parcours **AI Engineer** (OpenClassrooms) — *« Entraînez votre agent RL »*.

Un agent d'**apprentissage par renforcement** (Stable-Baselines3, PyTorch) apprend à poser en douceur
le module d'atterrissage **Eagle-1** sur une zone cible simulée (`LunarLander-v3`, Gymnasium). Le pilote
est ensuite exposé via une **API REST** (FastAPI), visualisé dans une **interface graphique** (Streamlit)
et suivi dans un **tableau de bord** de performances.

Le projet comprend aussi trois exercices guidés de montée en compétences : agent aléatoire sur
`CartPole-v1`, Q-Learning tabulaire sur `FrozenLake-v1`, DQN (manuel PyTorch puis SB3) sur `CartPole-v1`.

## Architecture (mission)

```
LunarLander-v3 (Gymnasium) ◄──── observation / action ────► agent SB3 (DQN / PPO)  ──► models/*.zip
                                                                     │                       │
        TensorBoard (logs/) ◄──── entraînement / optimisation ───────┘                       │
                                                                                             ▼
   GUI Streamlit (animation) ──► POST /play {état} ──► API FastAPI (charge le modèle une fois) ──► action
   Dashboard Streamlit       ◄── data/episodes/*.json  (journaux des parties jouées)
```

Toute la **logique RL est côté API (backend)** ; la GUI et le tableau de bord n'affichent que des résultats.

## Structure du dépôt

```
.
├── docs/            # Fiches de suivi (contexte, une fiche par exercice / étape de mission, mentor)
├── cours/           # Cours de synthèse : fondamentaux RL, Gymnasium, Q-Learning, DQN, PPO, SB3, déploiement
├── notebooks/       # Notebooks exercices 1-3 + notebook mission (livrable 1)
├── lander/          # Logique métier RL : environnement, chargement du modèle, épisodes, évaluation
├── api/             # API REST FastAPI (livrable 3) — endpoint /play
├── app/             # GUI Streamlit (livrable 4) + tableau de bord (livrable 5)
├── scripts/         # Scripts CLI : entraînement, évaluation, enregistrement vidéo, tuning
├── tests/           # Tests unitaires (API, modèle, épisodes)
├── models/          # Modèles SB3 sauvegardés (.zip) — non versionnés
├── logs/            # Journaux TensorBoard — non versionnés
├── videos/          # Vidéos RecordVideo — non versionnées
├── data/episodes/   # Journaux de parties jouées (dashboard) — non versionnés
└── eval/            # Rapports d'évaluation (tableaux d'expériences)
```

## Installation & reproduction

Prérequis : **Python 3.10–3.12** et [`uv`](https://docs.astral.sh/uv/). Tout tourne sur **CPU**.

```bash
# 1. swig est requis pour compiler Box2D (LunarLander) : l'installer une fois via uv
#    (alternative équivalente sur Ubuntu/WSL : sudo apt install swig)
uv tool install swig

# 2. Installer les dépendances dans un environnement isolé
uv sync --extra dev --extra ui --extra tune

# 3. (optionnel) configuration locale
cp .env.example .env.local

# 4. Vérifier les imports clés (gymnasium + Box2D, stable-baselines3, torch)
uv run python scripts/check_imports.py
```

## Utilisation (vue d'ensemble — voir `docs/` pour le détail)

```bash
# Notebooks (exercices + mission)
uv run jupyter lab

# Campagne d'expériences LunarLander (mission étape 2) : ~1 h 20, reprenable
uv run python scripts/tune.py                  # expériences manquantes seulement
uv run python scripts/tune.py --only dqn_eps   # une expérience précise
uv run python scripts/tune.py --force          # tout relancer
# → résultats dans eval/experiments.csv, courbes dans logs/, modèles dans models/

# Courbes d'entraînement
uv run tensorboard --logdir logs

# Enregistrer la vidéo d'atterrissages réussis (livrable 2) → videos/eagle1_landings.mp4
uv run python scripts/record_video.py                  # ~23 s, 3 atterrissages enchaînés
uv run python scripts/record_video.py --min-seconds 25 # vidéo plus longue

# API REST (livrable 3) → Swagger : http://localhost:8000/docs
uv run uvicorn api.main:app --reload
#   GET  /health    état de l'API et modèle servi
#   POST /play      un état (8 valeurs) → l'action choisie et le score des 4 actions
#   POST /episode   joue une partie complète côté serveur (animation GIF optionnelle)
#   GET  /episodes       parties journalisées et agrégats (source du tableau de bord)
#   GET  /episodes/{id}  déroulé complet d'une partie journalisée

# Tests et lint
uv run pytest
uv run ruff check .

# GUI (livrable 4) : joue une partie via l'API et affiche animation + télémétrie
uv run streamlit run app/gui.py                        # → http://localhost:8501
# Si l'API n'écoute pas sur le port par défaut, le lui indiquer :
API_URL=http://127.0.0.1:8001 uv run streamlit run app/gui.py --server.port 8502

# Tableau de bord (livrable 5) : agrégats du journal des parties
API_URL=http://127.0.0.1:8001 uv run streamlit run app/dashboard.py --server.port 8503
```

## Suivi du projet

L'avancement est tenu dans [`docs/fiche_taches_projet11.md`](docs/fiche_taches_projet11.md)
(livrables, statuts) ; chaque exercice / étape a sa fiche détaillée dans `docs/`.
