# 2. Gymnasium et les trois environnements du projet

## 2.1 Gymnasium en 30 secondes
Gymnasium (fork maintenu d'OpenAI Gym) fournit une **interface standard** entre agents et environnements.
Tous les algorithmes (SB3 compris) parlent cette interface.

```python
import gymnasium as gym

env = gym.make("CartPole-v1")                 # instancie l'environnement (+ wrappers par défaut)
obs, info = env.reset(seed=42)                # début d'épisode ; seed pour la reproductibilité
terminated = truncated = False
total_reward = 0.0
while not (terminated or truncated):
    action = env.action_space.sample()        # politique aléatoire
    obs, reward, terminated, truncated, info = env.step(action)   # 5 valeurs (API >= 0.26)
    total_reward += reward
env.close()
```

- **`terminated`** : fin « naturelle » de l'épisode définie par le MDP (mât tombé, crash, arrivée). La valeur
  de l'état suivant est **0** (pas de bootstrap).
- **`truncated`** : arrêt externe (limite de temps `TimeLimit`, sortie de zone). L'épisode s'arrête mais
  l'état n'est pas terminal au sens du MDP → un algorithme correct **continue de bootstrapper** (SB3 gère
  cela via `Monitor`/`TimeLimit`).
- **`info`** : dictionnaire libre (diagnostics). Avec `Monitor`, contient `episode` = {r, l, t} en fin d'épisode.
- Ancienne API Gym (tutoriels < 2022) : `done` unique et `step` à 4 valeurs, `reset` sans `info`. À traduire.

## 2.2 Les espaces
| Espace | Description | Exemple | `.sample()` |
|--------|-------------|---------|-------------|
| `Discrete(n)` | entiers 0..n−1 | actions CartPole `Discrete(2)` | un `int` |
| `Box(low, high, shape, dtype)` | vecteur réel borné | obs CartPole `Box(4,)` | un `ndarray` |
| `MultiDiscrete`, `MultiBinary`, `Dict`, `Tuple` | composés | non utilisés ici | |

Attributs utiles : `env.observation_space.shape`, `.low`, `.high`, `env.action_space.n`. Pourquoi c'est
crucial : une **Q-table** exige un état **discret** et fini ; **DQN** exige des actions **discrètes** ;
**PPO/A2C** acceptent discret ou continu (`Box`) ; SAC/TD3 exigent du continu.

## 2.3 Wrappers à connaître
- `gym.make(..., render_mode="rgb_array")` : `env.render()` renvoie une image `(H, W, 3)` uint8 → matplotlib,
  GIF, vidéo. `"human"` ouvre une fenêtre (inutilisable en headless/WSL : utiliser `SDL_VIDEODRIVER=dummy`).
- `TimeLimit` (ajouté automatiquement par `make`) : impose `max_episode_steps` → `truncated`.
- `gymnasium.wrappers.RecordVideo(env, video_folder, episode_trigger=...)` : enregistre des `.mp4` (moviepy).
- `gymnasium.wrappers.RecordEpisodeStatistics` : ajoute `info["episode"]`.
- SB3 : `stable_baselines3.common.monitor.Monitor` (journalise récompense/longueur par épisode,
  indispensable pour `rollout/ep_rew_mean`), `make_vec_env(env_id, n_envs=8)` (environnements parallèles).
- `env.unwrapped` : accès à l'environnement de base (ex. `env.unwrapped.desc` pour la carte FrozenLake).

## 2.4 CartPole-v1 (exercices 1 et 3)
Un chariot sur un rail doit maintenir un mât en équilibre.
- **Observation** `Box(4,)` : position x ∈ [−4.8, 4.8], vitesse ẋ, angle θ ∈ [−0.418, 0.418] rad (≈ ±24°),
  vitesse angulaire θ̇. Les bornes de vitesse sont ±inf.
- **Actions** `Discrete(2)` : 0 pousser à gauche, 1 pousser à droite.
- **Récompense** : +1 par pas tant que l'épisode dure.
- **terminated** : |x| > 2.4 ou |θ| > 12° (≈ 0.2095 rad). **truncated** : 500 pas.
- **Score** : aléatoire ≈ 20 ; « résolu » ≈ 475+ (max 500). Dynamique déterministe, mais état initial aléatoire.

## 2.5 FrozenLake-v1 (exercice 2)
Grille 4×4 : partir de S, atteindre G sans tomber dans un trou H.
```
S F F F        S = départ (état 0)     états numérotés ligne par ligne : 0..15
F H F H        F = glace (sûre)        G = état 15
F F F H        H = trou (fin, récompense 0)
H F F G        G = objectif (fin, récompense 1)
```
- **Observation** `Discrete(16)` : l'indice de la case (`row * 4 + col`).
- **Actions** `Discrete(4)` : 0 gauche, 1 bas, 2 droite, 3 haut.
- **Récompense** : 1.0 en atteignant G, 0 sinon → récompense **rare** (*sparse*).
- **`is_slippery=True`** (défaut) : l'action voulue n'est exécutée qu'avec probabilité 1/3 ; les deux
  directions perpendiculaires ont 1/3 chacune. Le MDP est **stochastique** : la politique optimale réussit
  ≈ 74 % des épisodes (limite théorique, pas un défaut d'apprentissage). `is_slippery=False` → 100 %.
- **truncated** : 100 pas. Variante `map_name="8x8"` (64 états).

## 2.6 LunarLander-v3 (mission Eagle-1)
Poser un module entre les deux drapeaux (zone cible en (0, 0)), moteurs à commande discrète, physique Box2D.
- **Observation** `Box(8,)` : x, y (position relative au pad), vx, vy, angle θ, vitesse angulaire, contact
  jambe gauche (0/1), contact jambe droite (0/1). Bornes ≈ ±2.5 (positions), ±10 (vitesses), ±2π (angle).
- **Actions** `Discrete(4)` : 0 ne rien faire, 1 moteur d'orientation gauche, 2 **moteur principal**,
  3 moteur d'orientation droit. (Variante `continuous=True` : `Box(2,)` — non retenue, cf. énoncé.)
- **Récompense par pas** (façonnée, *reward shaping*) : augmente quand le module se rapproche du pad, ralentit
  et se redresse ; diminue sinon ; **+10 par jambe en contact** ; **−0.03 par frame** de moteur latéral ;
  **−0.3 par frame** de moteur principal (**le carburant**) ; en fin d'épisode **+100 atterrissage réussi** /
  **−100 crash**.
- **terminated** : crash (corps touche le sol), sortie de l'écran (|x| ≥ 1), ou module au repos (atterri).
  **truncated** : 1 000 pas.
- **Score** : aléatoire ≈ −150 à −200 ; planer sans se poser ≈ 0–100 ; **≥ 200 = épisode résolu** (objectif
  de la mission : **moyenne > 200 sur 100 épisodes**).
- Paramètres : `gravity=-10.0`, `enable_wind=False`, `wind_power=15.0`, `turbulence_power=1.5` → tests de
  robustesse possibles. Le terrain est aléatoire hors de la zone cible (seed).
- Lecture métier : la récompense encode déjà **sécurité** (crash −100, jambes +10, vitesse/angle) et
  **carburant** (pénalités moteur) — exactement les priorités d'AstroDynamics.

## 2.7 Reproductibilité
- `env.reset(seed=s)` fixe le générateur de l'environnement ; `env.action_space.seed(s)` celui de `.sample()`.
- SB3 : `ALGO(..., seed=s)` fixe numpy/torch/env. Deux runs à seed identique sont identiques en CPU ;
  **changer de seed change parfois beaucoup le résultat** → évaluer sur plusieurs seeds.
