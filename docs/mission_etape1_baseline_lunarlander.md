# Mission — Étape 1 : Explorez l'environnement et établissez une base de référence

## Objectif
Avant de chercher la performance, **comprendre le terrain de jeu** et établir un **point de départ** : se
familiariser avec `LunarLander-v3` et entraîner un premier agent avec les **paramètres par défaut** pour
mesurer une performance initiale.

## Prérequis (énoncé)
- Exercices 1 à 3 réalisés, en particulier l'utilisation de Stable-Baselines3.

## Résultat attendu (énoncé)
- Un **premier modèle entraîné**, dont la **récompense moyenne est calculée et documentée** dans le
  notebook.

## Tâches

### M1.1 Explorez l'environnement
- [x] Notebook `notebooks/mission_eagle1_lunarlander.ipynb` (livrable 1)
- [x] Espaces : observation `Box(8,)` continue (position x/y, vitesses, angle, vitesse angulaire, contacts
      des deux jambes), action `Discrete(4)` (rien, moteur gauche, moteur principal, moteur droit)
- [x] Limites : 1 000 pas par épisode, seuil « résolu » = 200 (l'objectif de la mission)
- [x] Rendu `rgb_array` de l'état initial
- [x] Référence basse : politique aléatoire sur 50 épisodes → **−172,0 ± 111,0** (de −432,7 à +18,2)

### M1.2 Choisissez l'algorithme
- [x] Règle de l'énoncé : PPO pour le continu, **DQN pour le discret** → l'action est `Discrete(4)`
- [x] Nuance documentée : PPO accepte aussi le discret → les **deux** sont testés en base de référence,
      le plus prometteur sera optimisé à l'étape 2

### M1.3 Entraînez et évaluez les agents de référence
- [ ] DQN avec les paramètres par défaut, `evaluate_policy` sur **≥ 50 épisodes**
- [ ] PPO avec les paramètres par défaut, même évaluation
- [ ] Tableau comparatif (algorithme, pas, durée, moyenne ± écart-type) documenté dans le notebook
- [ ] Modèles de référence sauvegardés dans `models/`

## Points de vigilance (énoncé)
- **Ne pas passer trop de temps** à chercher un bon score à cette étape : l'objectif est un **pipeline
  fonctionnel**.
- Évaluer sur **au moins 50 épisodes** pour une mesure fiable.
- Adapter l'algorithme à l'espace d'action.

## Outils & ressources
- Gymnasium (documentation de LunarLander-v3), Stable-Baselines3, TensorBoard.

## Statut : EN COURS (M1.1 et M1.2 faits)
