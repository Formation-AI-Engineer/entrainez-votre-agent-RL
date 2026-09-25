# Mission — Étape 2 : Optimisez les hyperparamètres de votre agent

## Objectif
**Cœur de la mission.** À partir de la base de référence, expérimenter pour améliorer l'agent et dépasser
**de manière constante** une récompense moyenne de **200 points**, le seuil d'un atterrissage réussi.

## Prérequis (énoncé)
- Modèle de référence et sa performance (étape 1).

## Résultat attendu (énoncé)
- Un agent entraîné qui atteint une **récompense moyenne supérieure à 200 sur 100 épisodes d'évaluation**.

## Tâches

### M2.1 Campagne d'expériences
- [x] Script `scripts/tune.py` : une expérience par configuration, reprenable (saute celles déjà dans le
      CSV), journal `eval/experiments.csv`, courbes TensorBoard dans `logs/`, modèles dans `models/`
- [x] **Un seul hyperparamètre à la fois** à partir des valeurs par défaut de DQN, budget identique de
      100 000 pas, évaluation sur 50 épisodes :

| Expérience | Changement | Moyenne |
|---|---|---|
| `dqn_eps` | `exploration_final_eps` 0,05 → 0,1 | **95,0** |
| `dqn_explo` | `exploration_fraction` 0,1 → 0,12 | 37,3 |
| `dqn_buffer` | `buffer_size` 1e6 → 50 000 | 30,7 |
| `dqn_target` | `target_update_interval` 10 000 → 250 | −95,7 |
| `dqn_batch` | `batch_size` 32 → 128 | −105,7 |
| `dqn_net` | `net_arch` → [256, 256] | −108,8 |
| `dqn_gradsteps` | `gradient_steps` 1 → −1 | −131,7 |
| `dqn_lr` | `learning_rate` → 6,3e-4 | −134,5 |

*(référence : DQN par défaut = 15,5)*

### M2.2 Combinaisons, évaluées sur 100 épisodes
- [x] `dqn_combine` : réglages réunis, 500 000 pas → **192,1 ± 108,1** (69 % des épisodes ≥ 200)
- [x] `ppo_combine` : PPO réglé pour LunarLander, 1 000 000 pas, 16 environnements →
      **247,6 ± 27,1** (98 % des épisodes ≥ 200)

### M2.3 Documentation et sélection du modèle
- [x] Tableau des expériences et courbes comparées dans le notebook (relus depuis le CSV et les journaux)
- [x] Modèles prometteurs sauvegardés (`models/exp_*.zip`)
- [x] Meilleur modèle copié en **`models/best_model.zip`** + métadonnées `models/best_model.json`
- [x] Évaluation finale du modèle rechargé : **247,6 ± 27,1**, 98 % ≥ 200, aucun épisode négatif
      → **objectif de la mission atteint**

## Points de vigilance (énoncé)
- Le score cible de 200 doit être une **moyenne stable** (écart-type faible), pas un coup de chance.
- **Un seul hyperparamètre à la fois** pour isoler son effet.
- L'entraînement prend du temps : planifier les expériences.
- Utiliser TensorBoard pour visualiser et comparer les courbes.
- Documenter chaque expérience ; sauvegarder les modèles prometteurs.

## Outils & ressources
- Stable-Baselines3 (DQN, PPO), TensorBoard, article *Hyperparameter Tuning for Reinforcement Learning*
  (lien de l'énoncé), RL Baselines3 Zoo (hyperparamètres de référence).

## Statut : TERMINÉ (objectif > 200 atteint : 247,6 ± 27,1)
