# Contexte général — Projet 11

## Sujet
**Entraînez votre agent RL** (OpenClassrooms, parcours AI Engineer — 80 h).
Découvrir l'**apprentissage par renforcement (RL)** : un agent apprend à prendre des décisions par
**interaction** avec un environnement pour maximiser une **récompense cumulative**.

Concepts clés à maîtriser : état / observation, action, récompense, politique (*policy*), fonction de
valeur (*value function*), modèle, propriété de Markov et MDP, exploration vs exploitation, agents
*value-based* (Q-Learning, DQN) vs *policy-based* / *actor-critic* (PPO, A2C), synergie RL + Deep Learning.

## Organisation du projet (énoncé : 6 activités)

| # | Activité | Type | Environnement | Algorithme |
|---|----------|------|---------------|------------|
| R1 | DeepMind x UCL — *Introduction to Reinforcement Learning* | Vidéo (théorie) | — | — |
| R2 | *Reinforcement Learning with Stable Baselines 3 — Introduction* | Vidéo (pratique) | — | — |
| E1 | Découvrez les blocs de construction du RL | Exercice guidé | `CartPole-v1` | politique aléatoire |
| E2 | Entraînez un agent avec une table de décision (Q-table) | Exercice guidé | `FrozenLake-v1` | Q-Learning (from scratch, NumPy) |
| E3 | Remplacez la Q-table par un cerveau neuronal (DQN) | Exercice guidé | `CartPole-v1` | DQN manuel (PyTorch) + DQN SB3 |
| M | **Mission — Pilotez l'atterrisseur lunaire Eagle-1** | Mission (évaluée) | `LunarLander-v3` | DQN / PPO (SB3) + API + GUI + dashboard |

Les exercices sont **vérifiés avec le mentor** en session de mentorat (code partagé). **Seuls les
livrables de la mission sont évalués** au bilan et déposés sur la plateforme.

## Mission (résumé de l'énoncé)
Vous êtes **ingénieur Machine Learning junior spécialisé en RL** chez **AstroDynamics**, leader des
systèmes autonomes pour l'exploration spatiale. L'entreprise veut **automatiser les procédures
d'atterrissage** de ses modules pour améliorer la **sécurité** et optimiser la **consommation de
carburant** (facteur critique pour la durée des missions).

Objectif : développer le **pilote automatique** du nouveau module d'atterrissage **« Eagle-1 »** et
garantir un **atterrissage en douceur et précis sur une zone cible simulée** (`LunarLander-v3`).

Brief de mission du chef de projet R&D → 3 étapes guidées :
1. **Explorer l'environnement et établir une base de référence** (agent SB3 paramètres par défaut,
   `evaluate_policy` sur ≥ 50 épisodes).
2. **Optimiser les hyperparamètres** → **récompense moyenne > 200 sur 100 épisodes** (seuil d'un
   atterrissage réussi), **stable** (écart-type faible), un hyperparamètre à la fois, suivi TensorBoard.
3. **Déployer** une **API** (FastAPI/Flask, endpoint `/play` : état → action), une **GUI**
   (Streamlit/Gradio : visualisation d'une partie jouée) et un **tableau de bord** (Streamlit/Gradio/Looker
   Studio : courbes de récompense, moyenne, écart-type, décisions de l'IA selon les circonstances).

## Livrables attendus (mission — évalués)
| # | Livrable | Format |
|---|----------|--------|
| 1 | **Notebook** propre et commenté : exploration, choix de l'algorithme, entraînement, optimisation des hyperparamètres, évaluation finale | `.ipynb` ou lien Colab |
| 2 | **Vidéo** de 20 à 30 s montrant une performance réussie du pilote automatique | `.mp4` ou lien YouTube |
| 3 | **API** : interface pour interagir avec le modèle RL | `.py` (code source) |
| 4 | **Interface graphique (GUI)** : visualisation d'une partie jouée par l'agent | `.py` (code source) |
| 5 | **Tableau de bord** : suivi interactif des performances de l'agent | `.py` ou lien Looker Studio |

Le notebook doit aussi **documenter le code source et les instructions d'utilisation** de l'API / GUI /
dashboard. Les exercices 1–3 produisent un notebook (ipynb / Colab) non évalué.

Nommage du dépôt : zip `Titre_du_projet_nom_prenom` contenant
`Nom_Prenom_n°_nom_du_livrable_mmaaaa` (ex. `Camara_Lamine_1_Notebook_mission_092026`).
Date de démarrage du projet : **septembre 2026** → suffixe `092026`.

## Stack technique (énoncé + choix)
| Brique | Choix | Statut |
|--------|-------|--------|
| Environnements | **Gymnasium** (`CartPole-v1`, `FrozenLake-v1`, `LunarLander-v3`) | imposé |
| Algorithmes | **Stable-Baselines3** (DQN, PPO, A2C) — backend **PyTorch** | imposé |
| Q-Learning / DQN manuel | NumPy / PyTorch (from scratch) | imposé (exercices) |
| Suivi d'expériences | **TensorBoard** (`tensorboard_log`) | recommandé |
| Optimisation hyperparamètres | recherche manuelle (1 paramètre à la fois) + Optuna en complément | choix |
| API | **FastAPI** + Uvicorn (Swagger auto) | choix (FastAPI ou Flask) |
| GUI | **Streamlit** (rendu `rgb_array` → animation) | choix (Streamlit ou Gradio) |
| Tableau de bord | **Streamlit** + Plotly | choix (Streamlit / Gradio / Looker) |
| Vidéo | `gymnasium.wrappers.RecordVideo` (moviepy) | choix |
| Gestion d'env | **uv** (`pyproject.toml` + `uv.lock`), Python 3.11, CPU only | choix (Colab possible) |

## Points de vigilance transverses (énoncé)
- **Types d'espaces** : `Box` (continu) vs `Discrete` (discret) — « cette distinction sera cruciale plus tard »
  (choix de l'algorithme : DQN ⇒ actions discrètes ; PPO ⇒ discret **ou** continu).
- **API Gymnasium** : `env.step()` renvoie **5 valeurs** (`obs, reward, terminated, truncated, info`) ;
  boucle `while not (terminated or truncated)` ; `env.reset()` en début d'épisode ; `env.close()` à la fin.
- **Q-Learning** : mise à jour sur la paire `(state, action)` utilisée ; `max` pris sur `new_state` ;
  decay d'epsilon ; **ne plus modifier la Q-table en évaluation** (plus d'epsilon).
- **DQN** : rôle du `policy_net` vs `target_net` ; gestion des tenseurs PyTorch (`unsqueeze`, `gather`,
  `max(1)[0]`) ; `total_timesteps` = nombre d'**interactions**, pas d'épisodes.
- **Mission** : score cible **200 = moyenne stable** (écart-type faible), pas un coup de chance ;
  **un seul hyperparamètre à la fois** ; l'entraînement **prend du temps** → planifier, sauvegarder les
  modèles prometteurs ; **toute la logique RL côté API (backend)**, jamais côté GUI ; générateurs / petits
  batchs si saturation RAM.

## Session de bilan (rappel)
Fiche d'**autoévaluation** à compléter puis discutée avec le mentor : difficultés rencontrées, points
forts, actions à mener (cours à revoir, éléments à approfondir).
