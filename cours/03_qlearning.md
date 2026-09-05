# 3. Q-Learning tabulaire

## 3.1 Idée
Apprendre directement **Q*(s,a)** (valeur de faire a en s puis d'agir optimalement) dans une **table**
de taille |S| × |A| (16 × 4 pour FrozenLake), sans modèle de l'environnement, à partir de transitions
(s, a, r, s') observées. Une fois Q* connue, la politique optimale est **gloutonne** : π(s) = argmaxₐ Q(s,a).

## 3.2 La mise à jour (différence temporelle)
```
Q(s,a) ← Q(s,a) + α · [ r + γ · max_a' Q(s',a') − Q(s,a) ]
                        └────────── cible TD ─────────┘  └─ erreur TD ─┘
```
- **α** (`learning_rate`, 0.01–0.5) : part de la nouvelle information intégrée. Trop grand → oscillations ;
  trop petit → lent. FrozenLake : ≈ 0.1.
- **γ** (`discount_factor`) : voir chapitre 1 ; ≈ 0.95–0.99. La récompense unique arrive en G : γ propage
  sa valeur de proche en proche vers S (les cases proches de G ont des Q plus élevées).
- **max sur s'** : on suppose qu'on agira au mieux ensuite → Q-Learning est **off-policy** (la politique
  apprise est gloutonne, même si la politique de collecte explore). Variante **SARSA** (on-policy) :
  remplace `max_a' Q(s',a')` par `Q(s',a')` avec a' effectivement choisi.
- Si s' est **terminal** (`terminated`), la cible est simplement r (pas de bootstrap).

En Python :
```python
best_next = np.max(q_table[new_state, :])          # bien sur new_state, pas state
q_table[state, action] += lr * (reward + gamma * best_next - q_table[state, action])
```

## 3.3 Exploration ε-greedy et decay
```python
if np.random.rand() < epsilon:
    action = env.action_space.sample()             # explorer
else:
    action = np.argmax(q_table[state, :])          # exploiter
...
epsilon = max(epsilon_min, epsilon * epsilon_decay)   # en fin d'épisode
```
Sans exploration, l'agent peut ne jamais découvrir G (Q reste à 0 partout, argmax = action 0). Sans decay,
l'agent continue de tomber dans les trous par hasard. Ordres de grandeur : ε 1.0 → 0.01, decay 0.999–0.9995
sur 10 000–20 000 épisodes (ou decay linéaire). Astuce : `np.argmax` départage les ex æquo par le premier
indice → au tout début (table nulle) l'agent va toujours « à gauche » ; un tirage aléatoire parmi les
maxima est plus sain.

## 3.4 Boucle complète
```python
for episode in range(n_episodes):
    state, _ = env.reset()
    for step in range(max_steps):
        action = ...  # ε-greedy
        new_state, reward, terminated, truncated, _ = env.step(action)
        target = reward if terminated else reward + gamma * np.max(q_table[new_state, :])
        q_table[state, action] += lr * (target - q_table[state, action])
        state = new_state
        if terminated or truncated:
            break
    epsilon = max(epsilon_min, epsilon * epsilon_decay)
```

## 3.5 Évaluation
Politique **gloutonne pure** (ε = 0), **aucune mise à jour** de la table, `env.reset()` à chaque épisode,
compter les épisodes terminés avec `reward == 1.0` → **taux de réussite** sur 100–1 000 épisodes.
Attendu : ≈ 70–78 % (glissant), ≈ 100 % (non glissant), ≈ 1,5 % (aléatoire). Utiliser 1 000 épisodes réduit
l'intervalle de confiance (±1,4 pt au lieu de ±4,5 pt à 95 %).

## 3.6 Lire une Q-table
- Afficher `np.round(q_table, 3)` ; la ligne d'un trou reste nulle (jamais de sortie).
- Politique : `np.argmax(q_table, axis=1).reshape(4, 4)` puis remplacer par des flèches ← ↓ → ↑.
- En mode glissant, la politique optimale est contre-intuitive (elle « longe les murs » pour éviter les trous,
  car 2/3 des mouvements sont latéraux) : bonne illustration à commenter.
- Convergence : garantie si chaque paire (s,a) est visitée infiniment souvent et α décroît convenablement.

## 3.7 Limites → chapitre 4
- Taille de la table : 16 × 4 ici, mais CartPole a un état **continu** (infini) ; LunarLander aussi. On
  pourrait discrétiser (bins) mais le nombre de cases explose (malédiction de la dimension) et rien n'est
  partagé entre cases voisines.
- Solution : **approximer Q par une fonction paramétrée** (réseau de neurones) : c'est le DQN.
