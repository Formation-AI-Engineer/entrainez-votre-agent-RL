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
- [ ] Hyperparamètres : `learning_rate`, `discount_factor`, `epsilon` (valeur minimale et décroissance),
      nombre d'épisodes (milliers)
- [ ] Boucle d'entraînement : `reset()` à chaque épisode ; à chaque pas :
  - [ ] **epsilon-greedy** : nombre aléatoire < epsilon → action aléatoire ; sinon
        `np.argmax(q_table[state, :])`
  - [ ] `new_state, reward, terminated, truncated, info = env.step(action)`
  - [ ] **Bellman** : `q_table[state, action] = q_table[state, action] + lr * (reward + gamma *
        np.max(q_table[new_state, :]) - q_table[state, action])`
  - [ ] `state = new_state` ; fin si `terminated or truncated`
- [ ] **Réduire epsilon** à la fin de chaque épisode
- [ ] Progression affichée tous les N épisodes (taux de réussite récent, epsilon)
- [ ] Q-table finale (arrondie) et politique apprise en flèches sur la grille 4×4

### 2.3 Évaluez votre agent entraîné
- [ ] Boucle d'évaluation sur 100 épisodes : `action = np.argmax(q_table[state, :])`, **sans epsilon**,
      **sans modifier** la Q-table
- [ ] `reset()` à chaque épisode ; `total_wins += 1` si l'épisode se termine avec une récompense de 1.0
- [ ] Afficher `Taux de réussite sur 100 épisodes : XX%`
- [ ] Comparaison avec une politique aléatoire (même boucle d'évaluation)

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

## Statut : EN COURS (2.1 fait)
