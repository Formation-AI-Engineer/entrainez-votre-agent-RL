# Cours — Tout ce qu'il faut savoir pour le projet « Entraînez votre agent RL »

Un cours compact, orienté projet : chaque chapitre donne les notions **utiles pour réussir les
exercices, la mission Eagle-1 et la soutenance**, avec des renvois vers les fiches de `docs/`.

| # | Chapitre | À lire avant… |
|---|----------|---------------|
| 1 | [Fondamentaux de l'apprentissage par renforcement](01_fondamentaux_rl.md) | les vidéos R1/R2, exercice 1 |
| 2 | [Gymnasium et les trois environnements du projet](02_gymnasium_environnements.md) | exercice 1, mission étape 1 |
| 3 | [Q-Learning tabulaire](03_qlearning.md) | exercice 2 |
| 4 | [Deep Q-Network (DQN)](04_dqn.md) | exercice 3 |
| 5 | [Méthodes de politique : A2C et PPO](05_policy_gradient_ppo.md) | mission étapes 1–2 |
| 6 | [Stable-Baselines3 en pratique](06_stable_baselines3.md) | exercice 3, mission |
| 7 | [Hyperparamètres et méthodologie d'expérimentation](07_hyperparametres_experimentation.md) | mission étape 2 |
| 8 | [Déploiement : API, GUI, tableau de bord, vidéo](08_deploiement_api_gui_dashboard.md) | mission étape 3 |
| 9 | [Glossaire et questions de soutenance](09_glossaire_soutenance.md) | le bilan mentor |

## Fil conducteur
```
agent aléatoire ──► Q-table ──► Q-network (DQN) ──► bibliothèque (SB3) ──► agent optimisé ──► déployé
   (E1)              (E2)           (E3)               (E3, M1)              (M2)            (M3)
 CartPole          FrozenLake     CartPole           CartPole/Lunar        LunarLander    API/GUI/dash
```

## Les 10 idées à retenir
1. Le RL apprend **par interaction** : pas d'étiquettes, un **signal de récompense** et des essais-erreurs.
2. Tout est formalisé comme un **MDP** : état, action, transition, récompense, facteur d'actualisation γ.
3. L'objectif est de maximiser le **retour** (somme actualisée des récompenses), pas la récompense immédiate.
4. Une **politique** dit quoi faire ; une **fonction de valeur** dit combien ça vaut ; l'équation de
   **Bellman** relie les deux.
5. **Exploration vs exploitation** : ε-greedy, decay d'ε, entropie.
6. **Q-Learning** = apprendre Q(s,a) par bootstrap (`max` sur l'état suivant), *off-policy*.
7. **DQN** = Q-Learning + réseau de neurones + replay buffer + target network (stabilité).
8. **PPO** = optimiser directement la politique avec un critique et un objectif *clippé*, *on-policy*.
9. Le **type d'espace d'action** (`Discrete` / `Box`) conditionne l'algorithme.
10. Un résultat RL se juge sur une **moyenne + écart-type sur beaucoup d'épisodes et plusieurs seeds**.
