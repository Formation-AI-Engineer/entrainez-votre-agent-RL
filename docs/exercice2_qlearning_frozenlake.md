# Exercice 2 — Entraînez un agent avec une table de décision (Q-table)

## Objectif
Implémenter **de zéro** un premier algorithme d'apprentissage, le **Q-Learning** : construire une « table de
qualité » (**Q-table**) qui guide les décisions de l'agent pour résoudre `FrozenLake-v1`. Exercice
entièrement guidé, vérifié avec le mentor.

> Pourquoi FrozenLake et pas CartPole ? (énoncé) Pour des raisons pédagogiques : la simplicité de
> FrozenLake rend les concepts du Q-Learning plus directs. Nombre **fini** d'états (16 cases) et d'actions
> (4) → une valeur par couple (état, action) tient dans un tableau.

## Prérequis (énoncé)
- Exercice 1 terminé ; bases de **NumPy**.

## Résultats attendus (énoncé)
- Étape 1 : Q-table NumPy de dimensions **(16, 4)** remplie de zéros.
- Étape 2 : Q-table **remplie de valeurs apprises** après des milliers d'épisodes d'entraînement.
- Étape 3 : script qui calcule et affiche le **taux de réussite** sur un grand nombre d'épisodes
  (ex. « Taux de réussite sur 100 épisodes : 72% »).

> L'énoncé comporte **trois étapes**. Ajouts retenus, courts et utiles à la compréhension : carte du lac
> (2.1), progression affichée pendant l'entraînement et politique apprise en flèches (2.2), comparaison
> avec un agent aléatoire (2.3).

## Tâches

### 2.1 Préparez l'environnement et la Q-table
- [x] Notebook `notebooks/exercice2_frozenlake_qlearning.ipynb` (autonome, exécuté avec sorties)
- [x] `env = gym.make("FrozenLake-v1", is_slippery=True)` ; espaces `Discrete(16)` / `Discrete(4)`, 100 pas
      maximum, seuil « résolu » 0,7
- [x] Carte du lac (`env.unwrapped.desc`) avec les numéros d'état ; sens des actions (0 gauche, 1 bas,
      2 droite, 3 haut)
- [x] `n_states = env.observation_space.n`, `n_actions = env.action_space.n` (dimensions **dynamiques**)
- [x] `q_table = np.zeros((n_states, n_actions))` → forme `(16, 4)`

### 2.2 Implémentez la boucle de Q-Learning
- [x] Hyperparamètres : `LEARNING_RATE = 0.1`, `DISCOUNT_FACTOR = 0.99`, epsilon de 1.0 à 0.01
      (× 0.999 par épisode, minimum atteint après 4 603 épisodes), `N_TRAINING_EPISODES = 10_000`
- [x] Boucle d'entraînement : `reset()` à chaque épisode ; à chaque pas :
  - [x] **epsilon-greedy** : `rng.random() < epsilon` → action aléatoire ; sinon `np.argmax(q_table[state, :])`
  - [x] `new_state, reward, terminated, truncated, info = env.step(action)`
  - [x] **Bellman** sur la paire `(state, action)` avec `np.max(q_table[new_state, :])`
  - [x] `state = new_state` ; fin si `terminated or truncated`
- [x] **Réduire epsilon** à la fin de chaque épisode
- [x] Progression affichée tous les 1 000 épisodes : réussite de 5 % à 69 %, puis plateau 66–69 %
- [x] Q-table finale (arrondie) et politique apprise en flèches : identique à la politique optimale
      (réussite théorique ≈ 74 % en 100 pas)

### 2.3 Évaluez votre agent entraîné
- [x] Fonction `evaluate_agent(env, policy, n_episodes, seed)` : `reset()` à chaque épisode, action
      `np.argmax(q_table[state, :])` (politique `greedy_policy`), **sans epsilon**, **sans modifier** la
      Q-table, `total_wins += 1` si la récompense finale vaut 1.0
- [x] Afficher `Taux de réussite sur 100 épisodes : 69%`
- [x] Comparaison avec une politique aléatoire (même fonction) : **3 %**

### Vérification
- [ ] Partager le notebook au mentor (fichier `.ipynb` exécuté, sorties visibles)

## Points de vigilance (énoncé)
- Utiliser **`new_state`** pour la valeur Q future maximale (`np.max(q_table[new_state, :])`).
- La mise à jour porte sur la paire **`(state, action)`** utilisée pour la transition.
- **Réduire epsilon** à la fin de chaque épisode.
- **Ne plus modifier la Q-table** en évaluation ; **réinitialiser** l'environnement à chaque épisode
  d'évaluation.

## Outils & ressources
- NumPy, Gymnasium, tutoriel sur le Q-Learning (lien énoncé).

## Statut : TERMINÉ (reste : partage du notebook au mentor)
