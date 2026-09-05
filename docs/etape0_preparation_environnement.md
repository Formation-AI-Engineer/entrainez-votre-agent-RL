# Étape 0 — Préparez l'environnement de travail

## Objectif
Mettre en place un environnement Python **isolé et reproductible** couvrant tout le projet : environnements
Gymnasium (dont **Box2D** pour LunarLander), Stable-Baselines3 + PyTorch (CPU), TensorBoard, API FastAPI,
Streamlit. L'énoncé propose Google Colab ; on travaille **en local (WSL2, CPU)** avec un projet structuré
comme les projets précédents, Colab restant une option de secours pour les entraînements longs.

## Prérequis (énoncé)
- Librairies : `gymnasium` (environnements), `stable-baselines3` (algorithmes), `matplotlib` (visualisation),
  `numpy` (Q-table), `torch` (DQN manuel).
- Outils : Google Colab **ou** environnement local (retenu : `uv`, Python 3.11).

## Résultats attendus
- `pyproject.toml` + `uv.lock` avec toutes les dépendances, `uv sync` OK.
- Imports clés vérifiés : `gymnasium` + `LunarLander-v3` (Box2D), `stable_baselines3`, `torch`.
- Structure de dossiers en place, `.gitignore`, `README.md` initial, premier commit.

## Tâches

### 0.1 Initialisation du projet (uv)
- [x] `pyproject.toml` (nom `eagle1-rl-lander`), Python `>=3.10,<3.13` (`.python-version` = 3.11)
- [x] Environnements : `gymnasium[box2d,classic-control,toy-text,other]`, `pygame`, `moviepy`
- [x] RL : `stable-baselines3`, `torch` (**variante CPU** via index PyTorch `explicit`), `tensorboard`, `tqdm`, `rich`
- [x] Data/viz : `numpy`, `pandas`, `matplotlib`, `pyarrow`, `python-dotenv`
- [x] API : `fastapi`, `uvicorn[standard]`, `pydantic`, `httpx`
- [x] Extra `ui` : `streamlit`, `plotly`, `imageio` · extra `tune` : `optuna` · extra `dev` : `pytest`, `ruff`, `jupyter`, `ipykernel`, `nbformat`
- [x] `swig` installé via `uv tool install swig` (nécessaire pour compiler `box2d-py`, cf. vigilance)
- [x] `uv sync --extra dev --extra ui --extra tune` exécuté avec succès (`uv.lock` généré)

### 0.2 Vérification des imports clés
- [x] Script `scripts/check_imports.py` : `gymnasium`, `gym.make("CartPole-v1")`, `gym.make("FrozenLake-v1")`,
      `gym.make("LunarLander-v3")` (Box2D), `stable_baselines3` (DQN, PPO, `evaluate_policy`), `torch`, `tensorboard`
- [x] Vérifier un rendu `render_mode="rgb_array"` sur CartPole et LunarLander (pygame headless → `SDL_VIDEODRIVER=dummy`, `SDL_AUDIODRIVER=dummy`) — frames 400×600×3 OK
- [x] Vérifier `RecordVideo` (moviepy / ffmpeg embarqué via `imageio-ffmpeg`) sur un épisode aléatoire
- [x] Versions résolues (`uv run python scripts/check_imports.py` → RÉSULTAT : OK) :
      Python 3.11.14 · gymnasium 1.3.0 · stable-baselines3 2.9.0 · torch 2.14.0+cpu · numpy 2.4.6 ·
      pandas 3.0.5 · matplotlib 3.11.1 · tensorboard 2.21.0 · pygame 2.6.1 · moviepy 2.1.2 · fastapi 0.141.1 ·
      pydantic 2.13.5 · swig 4.5.0 (uv tool)
- [x] Espaces vérifiés : CartPole `Box(4,)`/`Discrete(2)` · FrozenLake `Discrete(16)`/`Discrete(4)` ·
      LunarLander-v3 `Box(8,)`/`Discrete(4)`

### 0.3 Structure de dossiers
- [x] `docs/` (fiches), `notebooks/` (exercices + mission), `lander/` (logique RL importable), `api/` (FastAPI),
      `app/` (GUI + dashboard Streamlit), `scripts/` (CLI), `tests/`
- [x] `models/`, `logs/`, `videos/`, `data/episodes/`, `eval/` (artefacts non versionnés sauf `.gitkeep`)

### 0.4 Fichiers de configuration
- [x] `.gitignore` (venv, `.env*`, `logs/`, `models/*.zip`, `videos/`, `data/episodes/`, `.idea`)
- [x] `.env.example` (`ENV_ID`, `MODEL_PATH`, `MODEL_ALGO`, `API_URL`, `EPISODES_LOG_DIR`, …)
- [x] `README.md` initial (objectifs, architecture, structure, reproduction)
- [x] Kernel Jupyter du projet (`uv run python -m ipykernel install --user --name eagle1`)

### 0.5 Premier commit
- [x] `git init`
- [x] Vérifier que le `.gitignore` filtre bien `.venv`, `logs/`, `models/*.zip`, `videos/`
- [x] Premier commit (structure + docs + `pyproject.toml` + `uv.lock` + PDF de l'énoncé) poussé sur
      `origin/main` — `git@github.com:Formation-AI-Engineer/entrainez-votre-agent-RL.git`

## Points de vigilance
- **Box2D / swig** : `gymnasium[box2d]` dépend de `box2d-py` (compilé depuis les sources) → `swig` doit
  être sur le `PATH` au moment du build. `swig` n'est pas installé sur la machine (pas de `apt`) → installé
  via `uv tool install swig` (binaire dans `~/.local/bin`, sans sudo, portable). Alternative
  équivalente : `sudo apt install swig` (swig ne sert qu'au build, une seule fois).
- **Pas de GPU** : `torch` épinglé sur l'index CPU (évite ~8 Go de runtime CUDA). Les entraînements
  LunarLander (10⁵–10⁶ pas) restent faisables en CPU (MLP petit), mais **longs** → planifier, lancer en
  arrière-plan, sauvegarder (`CheckpointCallback`/`EvalCallback`). Colab GPU n'apporte quasiment rien
  pour un MLP ; l'intérêt de Colab serait surtout de libérer la machine.
- **Rendu headless (WSL2)** : pygame sans écran → `render_mode="rgb_array"` + `SDL_VIDEODRIVER=dummy`
  (+ `SDL_AUDIODRIVER=dummy` pour éviter les avertissements ALSA) ;
  jamais `render_mode="human"` dans les scripts/API.
- **Vidéo** : `RecordVideo` nécessite `moviepy` ; ffmpeg fourni par `imageio-ffmpeg` (pas de ffmpeg système).
- **Versions** : Gymnasium ≥ 1.0 (API `step` à 5 valeurs, `LunarLander-v3` — le `v2` de beaucoup de
  tutoriels n'existe plus) ; SB3 ≥ 2.3 compatible Gymnasium 1.x.
- Ne **pas** versionner `.venv`, `logs/`, modèles `.zip`, vidéos (reconstructibles) — les livrables finaux
  sont copiés dans un dossier de dépôt à part (cf. `livrables_bilan.md`).

## Statut : TERMINÉ (env uv synchronisé, imports/environnements/vidéo vérifiés, premier commit poussé)
