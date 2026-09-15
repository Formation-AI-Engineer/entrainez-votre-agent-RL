# Mission — Étape 1 : Explorez l'environnement et établissez une base de référence

## Objectif
Avant de chercher la performance, **comprendre le terrain de jeu** et établir un **point de départ** :
se familiariser avec `LunarLander-v3` et entraîner un **premier agent avec les paramètres par défaut**
pour mesurer une performance initiale. Mettre en place rapidement un **pipeline fonctionnel**
(env → entraînement → évaluation → sauvegarde → TensorBoard).

## Prérequis (énoncé)
- Exercices 1 à 3 réalisés, en particulier l'utilisation de **Stable-Baselines3**.

## Résultats attendus (énoncé)
- Un **premier modèle entraîné** ; sa **récompense moyenne** calculée (`evaluate_policy`, **≥ 50
  épisodes**) et **documentée dans le notebook**.

## Tâches

### M1.1 Explorez LunarLander-v3
- [ ] Notebook `notebooks/mission_eagle1_lunarlander.ipynb` (livrable 1) — section « 1. Exploration »
- [ ] `env = gym.make("LunarLander-v3")` ; afficher les espaces :
  - observation `Box(8,)` : x, y, vx, vy, angle, vitesse angulaire, contact jambe gauche, contact jambe droite
  - action `Discrete(4)` : 0 ne rien faire, 1 moteur latéral gauche, 2 moteur principal, 3 moteur latéral droit
- [ ] Documenter la **fonction de récompense** (distance/vitesse/angle vers la zone cible, +10 par jambe au sol,
      −0.03 par frame moteur latéral, −0.3 par frame moteur principal (carburant !), −100 crash, +100 atterrissage ;
      épisode « résolu » à **200**) et les conditions de fin (`terminated` : crash / repos ; `truncated` : 1 000 pas)
- [ ] Lien métier : **sécurité** (éviter le crash, poser sur les deux jambes) et **carburant** (pénalité moteur) sont
      déjà encodés dans la récompense → l'objectif AstroDynamics = maximiser cette récompense
- [ ] Noter les paramètres de l'environnement (`gravity`, `enable_wind`, `wind_power`, `turbulence_power`,
      `continuous=True/False`) → version discrète retenue (énoncé), variantes vent/turbulence = test de robustesse
- [ ] Politique aléatoire sur 10 épisodes : récompense moyenne (≈ −150 à −200) + rendu `rgb_array` de
      quelques frames (matplotlib) pour illustrer le crash

### M1.2 Choisissez l'algorithme
- [ ] Appliquer la règle de l'énoncé : espace d'action **discret** → **DQN** ; PPO pour continu
- [ ] Justifier en markdown : DQN (value-based, off-policy, replay buffer, adapté au discret) vs PPO
      (on-policy, actor-critic, marche aussi en discret, souvent plus stable) → **les deux seront testés
      en baseline** ; le meilleur/plus stable sera retenu pour l'optimisation (étape 2)

### M1.3 Pipeline d'entraînement de référence
- [ ] Module `lander/` : `make_env(env_id, seed, render_mode)` (avec `Monitor`), `evaluate(model, n_episodes)`
      (renvoie moyenne, écart-type, taux de succès = épisodes ≥ 200, liste des récompenses),
      `save/load` du modèle selon l'algo
- [ ] Script `scripts/train.py --algo {DQN,PPO} --timesteps N --seed S --run-name X` : `tensorboard_log="logs/"`,
      `EvalCallback` (évaluation périodique + sauvegarde `best_model`), `CheckpointCallback`
- [ ] Script `scripts/evaluate.py --model … --episodes 100` : `evaluate_policy(deterministic=True)` +
      statistiques + export JSON dans `eval/`
- [ ] **Baseline DQN** : `DQN("MlpPolicy", env, verbose=1, tensorboard_log="logs/")`, paramètres par défaut,
      ~100 000 pas ; `evaluate_policy` sur **≥ 50 épisodes** → moyenne ± écart-type documentées
- [ ] **Baseline PPO** : idem (`PPO("MlpPolicy", …)`), ~200 000 pas ; même évaluation
- [ ] Sauvegarder `models/baseline_dqn.zip`, `models/baseline_ppo.zip` ; copier le tableau des résultats
      dans le notebook (section « 3. Baseline ») + capture TensorBoard `rollout/ep_rew_mean`
- [ ] Fixer les **seeds** (`env.reset(seed=…)`, `seed=` du modèle) pour la reproductibilité

### M1.4 Bilan de l'étape
- [ ] Tableau : algo · pas · durée · récompense moyenne · écart-type · % épisodes ≥ 200
- [ ] Constat attendu : baseline **< 200** (souvent négative ou ~0–100) → justifie l'étape 2
- [ ] Reporter dans `fiche_taches_projet11.md` (statut M1)

## Points de vigilance (énoncé)
- **Ne pas passer trop de temps** à chercher un bon score à cette étape : l'objectif est un **pipeline
  fonctionnel**.
- Évaluer sur **≥ 50 épisodes** pour une mesure fiable.
- Adapter l'algorithme à l'espace d'action (DQN discret / PPO continu).
- (Local) DQN par défaut SB3 : `learning_starts=100`, `train_freq=4`, `target_update_interval=10000`,
  `exploration_fraction=0.1` — prévus pour Atari, peu adaptés à LunarLander → baseline faible, normal.

## Outils & ressources
- Gymnasium (doc `LunarLander-v3`), Stable-Baselines3, TensorBoard, Colab (optionnel).

## Statut : À FAIRE
