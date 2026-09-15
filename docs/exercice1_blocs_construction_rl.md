# Exercice 1 — Découvrez les blocs de construction de l'Apprentissage par Renforcement

## Objectif
Première interaction avec un environnement RL : se familiariser avec le cycle fondamental
**observation → action → récompense** sur `CartPole-v1` (Gymnasium). Exercice **entièrement guidé**,
vérifié avec le mentor (code partagé en session de mentorat).

## Prérequis (énoncé)
- Librairies installées : `gymnasium`, `stable-baselines3`, `matplotlib` (étape 0).

## Résultats attendus (énoncé)
- Cellules affichant la **structure** de l'espace d'observation et de l'espace d'action, avec des exemples.
- Une boucle `for` de **10 épisodes** complets, boucle `while` interne jusqu'à fin d'épisode, action
  **aléatoire** à chaque pas, **récompense totale affichée** pour chaque épisode.

## Tâches

### 1.1 Créez et explorez un environnement
- [x] Notebook `notebooks/exercice1_cartpole_random.ipynb` (autonome, compatible Colab, exécuté avec sorties)
- [x] `env = gym.make("CartPole-v1")` (+ wrappers automatiques, `max_episode_steps=500`, seuil 475)
- [x] Afficher `env.observation_space` → `Box(4,)` : position/vitesse du chariot, angle/vitesse angulaire du mât
      (bornes, dtype) ; `env.action_space` → `Discrete(2)` : pousser à gauche / à droite
- [x] `observation_space.sample()` et `action_space.sample()` : exemples d'observation / action aléatoires
      (graines fixées) + comparaison avec une observation réelle `env.reset(seed=42)`
- [x] Noter le **type** de chaque espace (`Box` = continu, `Discrete` = discret) et pourquoi c'est crucial
      (choix des algorithmes : Q-table impossible sur un état continu → E2 sur FrozenLake, DQN en E3)
      → tableau comparatif CartPole / FrozenLake / LunarLander (Q-table ? DQN ? PPO ?)
- [x] Afficher un rendu `rgb_array` d'un état initial avec matplotlib
- [x] Bornes d'observation ≠ conditions d'échec : ±4,8 m / ±24° (espace) vs ±2,4 m / ±12° (`terminated`)

Fonctions écrites : `describe_space(space)`, `format_space(space)`, `summarize_env_spaces(env_id)`.

### 1.2 Implémentez une politique aléatoire
- [x] Boucle `for episode in range(10)` :
  - [x] `observation, info = env.reset()` (graine au 1er reset seulement) ; réinitialiser `total_reward = 0`,
        `terminated = truncated = False`
  - [x] `while not (terminated or truncated)` : `action = env.action_space.sample()` ;
        `observation, reward, terminated, truncated, info = env.step(action)` ; `total_reward += reward`
  - [x] Afficher `Épisode i : récompense totale = …` (+ nombre de pas et motif de fin)
- [x] `env.close()` en fin de script (dernière cellule du notebook)
- [x] Stocker les 10 récompenses, tracer un bar chart matplotlib, commenter la moyenne (~20) et la
      variance (politique aléatoire = référence basse ; CartPole « résolu » = 475+ sur 500 max)
      → **26,4 ± 10,1** (13 à 49), 10/10 épisodes `terminated`, bande ± 1 écart-type sur le graphique
- [x] Même boucle factorisée (`run_random_policy`) sur **1 000 épisodes** → **21,9 ± 11,2** ;
      moyennes sur 10 épisodes de 14,2 à 34,6 selon le bloc → justifie l'évaluation sur ≥ 50–100 épisodes

### 1.3 `terminated` vs `truncated`
- [x] Démonstration : politique aléatoire → `terminated` (30 pas, mât à −12,3°) ; heuristique à la main
      `angle + vitesse angulaire > 0` → `truncated` (500 pas) ; conséquence pour le masque `(1 - dones)`
      du DQN (E3)
- Théorie (épisode, `terminated`/`truncated`, `info`) non reprise dans le notebook : voir
  `cours/02_gymnasium_environnements.md` et `cours/09_glossaire_soutenance.md`
- [x] Notebook prêt au partage : badge « Open in Colab » + cellule d'installation Colab (conditionnelle)
- [ ] Partager le notebook au mentor (ipynb / lien Colab)

Fonctions ajoutées : `random_policy`, `balancing_policy`, `run_episode` (type `Policy`).

> Note : l'énoncé ne comporte que **deux étapes** (1.1 et 1.2). Le reste (tableau des 3 environnements,
> rendu, bilan chiffré, 1 000 épisodes, tâche 1.3) va au-delà : on garde ce qui est pertinent après relecture.

## Points de vigilance (énoncé)
- `env.step()` retourne **5 valeurs** : stocker les cinq.
- Continuer la boucle **tant que ni `terminated` ni `truncated`**.
- **Réinitialiser** `total_reward`, `terminated`, `truncated` au début de chaque épisode.
- `env.close()` à la fin.
- `Box` (continu) vs `Discrete` (discret) — distinction cruciale pour la suite.

## Outils & ressources
- Gymnasium — guide de base sur les environnements, exemple d'utilisation de base.
- Google Colab (optionnel).

## Statut : TERMINÉ (reste : partage du notebook au mentor)
