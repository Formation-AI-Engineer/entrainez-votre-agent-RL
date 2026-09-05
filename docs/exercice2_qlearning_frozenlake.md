# Exercice 2 — Entraînez un agent avec une table de décision (Q-table)

## Objectif
Implémenter **de zéro** un premier algorithme d'apprentissage : le **Q-Learning**. Construire une
« table de qualité » (**Q-table**) qui guide l'agent pour résoudre `FrozenLake-v1`. Exercice guidé,
vérifié avec le mentor.

> Pourquoi FrozenLake et pas CartPole ? Nombre **fini** d'états (16 cases) et d'actions (4) → Q-table
> possible ; CartPole a un état continu (`Box`) → impossible sans discrétisation (d'où le DQN en E3).

## Prérequis (énoncé)
- Exercice 1 terminé ; bases de **NumPy** ; hyperparamètres définis (`learning_rate`, `discount_factor`,
  `epsilon`, decay, nombre d'épisodes).

## Résultats attendus (énoncé)
- Q-table NumPy de dimensions **(16, 4)** initialisée à zéro.
- Q-table **remplie de valeurs apprises** après des milliers d'épisodes.
- Script d'évaluation affichant le **taux de réussite** sur un grand nombre d'épisodes
  (ex. « Taux de réussite sur 100 épisodes : 72% »).

## Tâches

### 2.1 Préparez l'environnement et la Q-table
- [ ] Notebook `notebooks/exercice2_frozenlake_qlearning.ipynb`
- [ ] `env = gym.make("FrozenLake-v1")` (par défaut `is_slippery=True`, carte 4×4) ; afficher les espaces
      (`Discrete(16)`, `Discrete(4)`) et la signification des actions (0 gauche, 1 bas, 2 droite, 3 haut)
- [ ] `n_states = env.observation_space.n`, `n_actions = env.action_space.n` (dimensions **dynamiques**)
- [ ] `q_table = np.zeros((n_states, n_actions))` → vérifier `shape == (16, 4)`
- [ ] Afficher la carte (`env.unwrapped.desc`) et expliquer S/F/H/G, récompense 1.0 uniquement à l'arrivée

### 2.2 Implémentez la boucle de Q-Learning
- [ ] Hyperparamètres : `learning_rate` (α ≈ 0.1), `discount_factor` (γ ≈ 0.99), `epsilon` = 1.0,
      `epsilon_min` ≈ 0.01, `epsilon_decay` (≈ 0.999 multiplicatif ou linéaire), `n_episodes` (≥ 10 000),
      `max_steps` par épisode (ex. 100)
- [ ] Boucle d'entraînement : pour chaque épisode `state, _ = env.reset()` ; pour chaque pas :
  - [ ] **epsilon-greedy** : `if np.random.rand() < epsilon: action = env.action_space.sample()`
        `else: action = np.argmax(q_table[state, :])`
  - [ ] `new_state, reward, terminated, truncated, _ = env.step(action)`
  - [ ] **Bellman** : `q_table[state, action] += lr * (reward + gamma * np.max(q_table[new_state, :]) - q_table[state, action])`
  - [ ] `state = new_state` ; sortir si `terminated or truncated`
- [ ] **Decay d'epsilon** en fin d'épisode (`epsilon = max(epsilon_min, epsilon * epsilon_decay)`)
- [ ] Suivre la récompense par épisode ; tracer le taux de succès glissant (fenêtre 100/500) et l'évolution
      d'epsilon avec matplotlib
- [ ] Afficher la Q-table finale (arrondie) et la **politique gloutonne** dérivée (flèches sur la grille 4×4)

### 2.3 Évaluez votre agent entraîné
- [ ] Boucle d'évaluation sur `n_eval = 100` (ou 1 000) épisodes : `action = np.argmax(q_table[state, :])`
      **sans epsilon**, **sans mise à jour** de la Q-table
- [ ] `env.reset()` à chaque épisode ; `total_wins += 1` si l'épisode se termine avec `reward == 1.0`
- [ ] Afficher `Taux de réussite sur 100 épisodes : XX%` (attendu ≈ 70–80 % en mode glissant)
- [ ] Bonus : comparer avec `is_slippery=False` (≈ 100 %) et avec une politique aléatoire (≈ 1–2 %) ;
      tester l'effet de γ ou du nombre d'épisodes (première intuition du tuning d'hyperparamètres)

### 2.4 Restitution
- [ ] Cellules markdown : formule de Bellman commentée, exploration/exploitation, pourquoi le decay,
      limites du tabulaire (explosion du nombre d'états → E3)
- [ ] Partager au mentor

## Points de vigilance (énoncé)
- Utiliser **`new_state`** pour la valeur Q future maximale (`np.max(q_table[new_state, :])`).
- La mise à jour porte sur la paire **`(state, action)`** utilisée pour la transition.
- **Réduire epsilon** à la fin de chaque épisode.
- **Ne plus modifier la Q-table** en évaluation ; **réinitialiser** l'environnement à chaque épisode.
- FrozenLake est **stochastique** (`is_slippery`) : une politique parfaite n'atteint pas 100 % ; les
  récompenses sont **rares** (1.0 seulement à l'arrivée) → l'apprentissage démarre lentement.

## Outils & ressources
- NumPy, Gymnasium (FrozenLake), tutoriel sur le Q-Learning (lien énoncé).

## Statut : À FAIRE
