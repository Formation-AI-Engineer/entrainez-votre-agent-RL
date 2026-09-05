# Mission — Étape 2 : Optimisez les hyperparamètres de votre agent

## Objectif
**Cœur de la mission.** À partir de la baseline, **expérimenter** pour améliorer l'agent et dépasser **de
manière constante** une récompense moyenne de **200 points** (seuil d'un atterrissage réussi) :
**> 200 en moyenne sur 100 épisodes d'évaluation**, avec un **écart-type faible**.

## Prérequis (énoncé)
- Modèle de référence et sa performance (étape 1).

## Résultats attendus (énoncé)
- Un **agent entraîné** avec **récompense moyenne > 200 sur 100 épisodes**.
- Chaque expérience **documentée dans le notebook** : paramètres modifiés → résultat.
- Courbes **TensorBoard** comparant les expériences ; **modèles prometteurs sauvegardés**.

## Tâches

### M2.1 Protocole d'expérimentation
- [ ] Définir le protocole : **un hyperparamètre à la fois**, même `seed`, même budget de pas, évaluation
      finale `evaluate_policy(n_eval_episodes=100, deterministic=True)` → moyenne, écart-type, % succès
- [ ] Journal d'expériences `eval/experiments.csv` (ou `.md`) : run · algo · paramètre modifié · valeur ·
      pas · durée · moyenne · écart-type · % ≥ 200 · verdict — alimenté automatiquement par `scripts/train.py`
- [ ] Convention de nommage des runs TensorBoard : `{algo}_{param}={valeur}_{seed}` ; `logs/` organisé par algo
- [ ] Choisir l'algorithme à optimiser (DQN par l'énoncé ; PPO si nettement meilleur en baseline) — justifier

### M2.2 Expériences DQN (un paramètre à la fois)
Point de départ conseillé (valeurs réputées efficaces sur LunarLander, cf. RL Baselines3 Zoo) à vérifier
expérimentalement, en partant de la baseline et en ne changeant qu'un axe par run :
- [ ] `learning_rate` : 1e-4 → 6.3e-4 → 1e-3
- [ ] `buffer_size` : 50 000 → 100 000 · `learning_starts` : 100 → 10 000
- [ ] `batch_size` : 32 → 64 → 128
- [ ] `gamma` : 0.98 → 0.99 → 0.999
- [ ] `target_update_interval` : 250 → 1 000 → 10 000 · `train_freq` / `gradient_steps` (4 / −1)
- [ ] `exploration_fraction` : 0.1 → 0.12 → 0.2 · `exploration_final_eps` : 0.05 → 0.1
- [ ] `policy_kwargs=dict(net_arch=[256, 256])` vs `[64, 64]` (défaut)
- [ ] Budget `total_timesteps` : 1e5 → 3e5 → 5e5 (le budget est aussi un hyperparamètre)

### M2.3 Expériences PPO (si retenu / en comparaison)
- [ ] `n_steps` (1 024–2 048), `batch_size` (64), `n_epochs` (4–10), `gae_lambda` (0.98), `gamma` (0.999),
      `ent_coef` (0.01), `learning_rate` (3e-4 → linéaire), `n_envs` (8–16 via `make_vec_env`) ; budget 1e6 pas

### M2.4 Recherche automatique (complément, extra `tune`)
- [ ] `scripts/tune.py` : étude **Optuna** (TPE + pruning `MedianPruner`) sur l'espace ci-dessus, budget
      réduit par essai, objectif = récompense moyenne d'évaluation ; résultats dans `optuna.db` + tableau
- [ ] Ré-entraîner la meilleure configuration avec le budget complet ; comparer à la meilleure recherche manuelle

### M2.5 Sélection et validation du modèle final
- [ ] `EvalCallback` (eval toutes les N étapes, `best_model_save_path`) pour capturer le meilleur checkpoint
      (la courbe DQN peut redescendre après un pic)
- [ ] Évaluation finale du meilleur modèle : **100 épisodes**, `deterministic=True`, **plusieurs seeds
      d'environnement** → moyenne > 200, écart-type faible (cible < 40–50), distribution (histogramme, boxplot)
- [ ] Robustesse (bonus) : évaluer avec `enable_wind=True` / turbulence ; commenter
- [ ] Copier le modèle retenu en `models/best_model.zip` (+ `models/best_model.json` : algo, hyperparamètres,
      métriques, date) → servi par l'API (étape 3)
- [ ] Notebook — section « 4. Optimisation des hyperparamètres » : tableau des expériences, captures TensorBoard,
      analyse de l'effet de chaque paramètre, courbe finale ; section « 5. Évaluation finale »

## Points de vigilance (énoncé)
- Le **score cible de 200 est une moyenne stable** (écart-type faible), pas un coup de chance sur un épisode.
- **Un seul hyperparamètre à la fois** pour isoler son effet.
- **L'entraînement prend du temps** : patience, **planifier** les expériences (lancer en arrière-plan / la
  nuit, `nohup`), **sauvegarder** les modèles prometteurs.
- Utiliser **TensorBoard** (ou équivalent) pour visualiser / comparer les courbes.
- (Local) Comparer des runs à `seed` identique ; la variance inter-seeds de DQN est élevée → confirmer un
  gain sur ≥ 2 seeds avant de conclure. Le journal ne doit contenir que des runs **terminés** et évalués.
- (Local) RAM : `buffer_size` 100 000 × obs(8) est léger ; pas de risque ici, mais éviter d'accumuler des
  environnements de rendu dans le notebook.

## Outils & ressources
- SB3 (DQN, PPO, callbacks), TensorBoard, Optuna, article *Hyperparameter Tuning for Reinforcement
  Learning* (lien énoncé), RL Baselines3 Zoo (hyperparamètres de référence).

## Statut : À FAIRE
