# 7. Hyperparamètres et méthodologie d'expérimentation

## 7.1 Ce qu'on mesure vraiment
Un agent RL est **stochastique** (seed d'env, seed d'init, exploration). Un score sur un épisode ne dit
rien. Le résultat à reporter est toujours :
- **moyenne** et **écart-type** de la récompense sur **N ≥ 100 épisodes d'évaluation** (`deterministic=True`) ;
- le **taux de succès** (épisodes ≥ 200) et, idéalement, la **distribution** (histogramme / boxplot) ;
- de préférence sur **≥ 2–3 seeds** d'entraînement, car deux runs identiques sauf la seed peuvent différer
  de 50–100 points avec DQN.

Intervalle de confiance à 95 % ≈ ±1.96 · σ/√N : avec σ = 60 et N = 100, ±12 points. « > 200 stable » veut
donc dire une moyenne nettement au-dessus (≈ 230–280) avec σ ≲ 40–60, pas 201 ± 90.

## 7.2 Protocole (énoncé : un hyperparamètre à la fois)
1. Fixer une **configuration de référence** (baseline étape 1) et un **budget** de pas.
2. Ne changer **qu'un** paramètre par run (contrôle des variables → attribution de l'effet).
3. Même **seed** entre runs comparés (puis confirmer le gain sur une 2ᵉ seed).
4. Évaluer avec **le même protocole** (env d'éval séparé, 100 épisodes, déterministe, meilleur checkpoint).
5. **Journaliser** chaque run : nom, paramètre, valeur, pas, durée, moyenne, σ, % succès, verdict, commentaire.
6. Garder le meilleur, itérer sur le paramètre suivant (recherche « coordonnée par coordonnée »).
7. Valider la configuration finale avec un budget plus long et plusieurs seeds.

## 7.3 Effet attendu de chaque paramètre (DQN, LunarLander)
| Paramètre | Trop bas | Trop haut | Point de départ |
|-----------|----------|-----------|-----------------|
| `learning_rate` | apprentissage lent | divergence, oscillations | 1e-4 → 6.3e-4 |
| `gamma` | myope : plane sans se poser (évite le risque du contact) | cibles bruitées, lent | 0.99 → 0.999 |
| `buffer_size` | oubli, sur-apprentissage récent | données obsolètes | 50 000–100 000 |
| `batch_size` | gradient bruité | lent par pas | 64–128 |
| `learning_starts` | apprend sur un buffer vide | retarde | 0–10 000 |
| `target_update_interval` | cible instable | apprentissage lent | 250–1 000 |
| `train_freq`/`gradient_steps` | sous-exploitation des données | sur-ajustement au buffer | 4 / −1 |
| `exploration_fraction` | fige trop tôt une mauvaise politique | explore trop longtemps | 0.1–0.2 |
| `exploration_final_eps` | politique trop gloutonne en fin | bruit résiduel | 0.05–0.1 |
| `net_arch` | sous-capacité | lent, sur-ajustement | [256, 256] |
| `total_timesteps` | pas convergé | temps | 1e5 → 5e5 |

Référence connue (RL Baselines3 Zoo, LunarLander) — à **retrouver expérimentalement**, pas à copier :
DQN : `lr=6.3e-4, batch_size=128, buffer_size=50 000, learning_starts=0, gamma=0.99,
target_update_interval=250, train_freq=4, gradient_steps=-1, exploration_fraction=0.12,
exploration_final_eps=0.1, net_arch=[256, 256], n_timesteps=1e5`.
PPO : `n_envs=16, n_steps=1024, batch_size=64, n_epochs=4, gae_lambda=0.98, gamma=0.999, ent_coef=0.01,
n_timesteps=1e6`.

## 7.4 Lire une courbe d'apprentissage
- Monte puis plateau > 200 : bon ; vérifier la stabilité sur les derniers 20 % de l'entraînement.
- Monte puis **s'effondre** : classique DQN (cible mobile, lr trop haut, buffer trop petit) → garder le
  meilleur checkpoint, baisser lr, augmenter `target_update_interval` ou le buffer.
- Plateau à 0–100 avec `ep_len_mean` ≈ 1 000 : l'agent **plane** (évite le crash mais ne se pose pas) →
  γ plus élevé (valoriser le +100 lointain), plus de pas, exploration plus longue.
- Bruit énorme entre épisodes : normal en cours d'apprentissage (ε > 0) ; juger sur l'évaluation déterministe.
- Deux seeds très différentes : pas de conclusion sur un seul run.

## 7.5 Recherche automatique (Optuna) — en complément
```python
def objective(trial):
    params = dict(learning_rate=trial.suggest_float("lr", 1e-4, 1e-3, log=True),
                  gamma=trial.suggest_categorical("gamma", [0.98, 0.99, 0.995, 0.999]),
                  batch_size=trial.suggest_categorical("batch", [32, 64, 128]),
                  target_update_interval=trial.suggest_categorical("tui", [250, 1000, 5000]))
    model = DQN("MlpPolicy", env, seed=0, **params)
    model.learn(100_000)
    mean, _ = evaluate_policy(model, eval_env, n_eval_episodes=30)
    return mean
study = optuna.create_study(direction="maximize", pruner=optuna.pruners.MedianPruner(),
                            storage="sqlite:///optuna.db", study_name="dqn_lunar")
study.optimize(objective, n_trials=30)
```
Le *pruning* interrompt les essais mauvais tôt (callback qui reporte la valeur intermédiaire). Budget : 30
essais × 100 k pas ≈ plusieurs heures CPU → à lancer en arrière-plan. Ré-entraîner ensuite la meilleure
configuration avec le budget complet et plusieurs seeds. Présenter cela comme un **complément** à la
démarche manuelle exigée par l'énoncé.

## 7.6 Organisation pratique
- Un script `train.py` paramétré (algo, hyperparamètres, seed, budget, nom de run) qui **écrit une ligne**
  dans `eval/experiments.csv` à la fin → le notebook lit ce fichier pour le tableau récapitulatif.
- Nommer les runs `dqn_lr6e-4_s0`, `dqn_gamma0.999_s0`… ; conserver `models/<run>/best_model.zip`.
- Lancer les longs runs avec `nohup uv run python scripts/train.py ... > logs/run.log &`.
- Noter **la durée** : elle fait partie du compte rendu (faisabilité CPU).
