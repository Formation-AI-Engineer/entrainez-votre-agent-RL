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

## 2.3 Les wrappers

### La pile de wrappers par défaut
Après `env = gym.make("CartPole-v1")`, `print(env)` affiche
`<TimeLimit<OrderEnforcing<PassiveEnvChecker<CartPoleEnv<CartPole-v1>>>>>` : `env` n'est pas directement
CartPole, mais **CartPole emboîté dans trois enveloppes**. On la lit de l'intérieur vers l'extérieur :

```
TimeLimit( OrderEnforcing( PassiveEnvChecker( CartPoleEnv ) ) )
```

| Couche | Rôle |
|---|---|
| `CartPoleEnv` | **la vraie simulation** : les équations physiques du chariot et du mât, la récompense de +1, la détection d'échec (`terminated`) |
| `PassiveEnvChecker` | un **contrôleur** : aux premiers appels, il vérifie que l'environnement respecte l'API Gymnasium (types renvoyés, observation dans son espace…). En cas d'anomalie il affiche un avertissement, sans rien bloquer, d'où « passif » |
| `OrderEnforcing` | un **garde-fou d'ordre** : il lève une erreur si on appelle `step()` avant `reset()`, car on ne peut pas jouer une partie non commencée |
| `TimeLimit` | un **chronomètre** : il compte les pas et renvoie `truncated=True` au 500ᵉ pas |

**Comment ça marche à chaque `env.step(action)`** : l'appel traverse les couches de l'extérieur vers
l'intérieur jusqu'à `CartPoleEnv`, qui calcule le nouvel état. Le résultat remonte ensuite, et chaque
couche peut le compléter au passage.

**Conséquence importante** : `terminated` et `truncated` ne viennent **pas du même endroit**.
- `terminated` est décidé par **`CartPoleEnv`**, par la physique : le mât est tombé.
- `truncated` est décidé par **`TimeLimit`**, un wrapper extérieur à la simulation : on arrête d'observer.

C'est exactement la distinction de la partie 3 du notebook de l'exercice 1. La limite de temps
n'appartient pas au problème physique, elle est ajoutée par-dessus.

Pour atteindre la simulation nue sous les enveloppes, on utilise `env.unwrapped` (par exemple pour lire
les seuils d'échec de CartPole : 2,4 m et 12°).

### `env.spec` : la fiche d'identité
`env.spec` est la **fiche d'enregistrement** de l'environnement dans le catalogue. Deux champs utiles :

**`max_episode_steps`** (500 pour CartPole-v1) : c'est la limite de pas utilisée par `TimeLimit`. Au-delà,
l'épisode est tronqué. 500 est donc aussi le **score maximal possible** d'un épisode (+1 par pas).

**`reward_threshold`** (475 pour CartPole-v1) : c'est le seuil **conventionnel** à partir duquel on
considère l'environnement « résolu » : une récompense moyenne d'au moins 475.
- C'est une **information de référence**. Gymnasium ne s'en sert pas lui-même, rien ne se passe si on la
  dépasse.
- Pour LunarLander-v3, ce seuil vaut **200** : c'est exactement l'objectif de la mission.

### Autres options et wrappers à connaître
- `gym.make(..., render_mode="rgb_array")` : `env.render()` renvoie une image `(H, W, 3)` uint8 → matplotlib,
  GIF, vidéo. `"human"` ouvre une fenêtre (inutilisable en headless/WSL : utiliser `SDL_VIDEODRIVER=dummy`).
- `gymnasium.wrappers.RecordVideo(env, video_folder, episode_trigger=...)` : enregistre des `.mp4` (moviepy).
- `gymnasium.wrappers.RecordEpisodeStatistics` : ajoute `info["episode"]`.
- SB3 : `stable_baselines3.common.monitor.Monitor` (journalise récompense/longueur par épisode,
  indispensable pour `rollout/ep_rew_mean`), `make_vec_env(env_id, n_envs=8)` (environnements parallèles).
- `env.unwrapped` : accès à l'environnement de base (ex. `env.unwrapped.desc` pour la carte FrozenLake).

## 2.4 Les trois environnements en bref
**Vocabulaire** : Gymnasium a **un seul catalogue** (le registre interrogé par `gym.make`) ; CartPole,
FrozenLake et LunarLander sont **trois environnements** de ce catalogue. Ils appartiennent à trois
**familles** différentes, qui sont exactement les extras installés dans le `pyproject.toml` du projet :
`classic-control`, `toy-text` et `box2d`.

Le suffixe `-v1` ou `-v3` est le **numéro de version** propre à chaque environnement. Il ne se compare pas
d'un environnement à l'autre.

**CartPole-v1** (famille *classic control*, problèmes classiques de physique)
- **Tâche** : un mât est posé en équilibre sur un chariot. L'agent pousse le chariot à gauche ou à droite
  pour empêcher le mât de tomber.
- **Observation** : 4 nombres réels (position et vitesse du chariot, angle et vitesse angulaire du mât).
  L'espace est **continu**.
- **Actions** : 2 (gauche, droite).
- **Récompense** : +1 par pas où le mât tient.
- **Fin** : `terminated` si le mât dépasse 12° ou si le chariot sort de ±2,4 m ; `truncated` à 500 pas.
  Il est « résolu » à partir d'une moyenne de 475.

**FrozenLake-v1** (famille *toy text*, petits jeux sur grille)
- **Tâche** : traverser un lac gelé de 4×4 cases, du départ (S) à l'arrivée (G), sans tomber dans les
  trous (H).
- **Observation** : **un seul entier**, le numéro de la case (0 à 15). L'espace est **discret**.
- **Actions** : 4 (gauche, bas, droite, haut).
- **Récompense** : 1 seulement en atteignant l'arrivée, 0 partout ailleurs. La récompense est **rare**
  (*sparse*).
- **Particularité** : la glace est **glissante**. L'action demandée n'est exécutée qu'une fois sur trois ;
  sinon l'agent glisse sur le côté. L'environnement est donc **stochastique** (aléatoire).
- **Fin** : `terminated` dans un trou ou à l'arrivée ; `truncated` à 100 pas.

**LunarLander-v3** (famille *Box2D*, simulée par un vrai moteur physique 2D)
- **Tâche** : poser un module lunaire en douceur entre deux drapeaux. C'est l'Eagle-1 de la mission.
- **Observation** : 8 nombres (position x/y, vitesses x/y, angle, vitesse angulaire, contact de la jambe
  gauche, contact de la jambe droite). L'espace est **continu**.
- **Actions** : 4 (ne rien faire, moteur latéral gauche, moteur principal, moteur latéral droit).
- **Récompense** : riche et **détaillée à chaque pas** :
  - gain si le module se rapproche de la zone et ralentit ;
  - +10 par jambe posée ;
  - −0,3 par pas de moteur principal, ce qui représente le carburant ;
  - −100 en cas de crash, +100 pour un atterrissage réussi.
- **Fin** : crash, sortie de l'écran ou module posé au repos ; `truncated` à 1 000 pas. Il est « résolu »
  à partir d'une moyenne de **200**, le seuil de la mission.

Les sections suivantes détaillent chaque environnement.

## 2.5 CartPole-v1 (exercices 1 et 3)
Un chariot sur un rail doit maintenir un mât en équilibre.
- **Observation** `Box(4,)` : position x ∈ [−4.8, 4.8], vitesse ẋ, angle θ ∈ [−0.418, 0.418] rad (≈ ±24°),
  vitesse angulaire θ̇. Les bornes de vitesse sont ±inf.
- **Actions** `Discrete(2)` : 0 pousser à gauche, 1 pousser à droite.
- **Récompense** : +1 par pas tant que l'épisode dure.
- **terminated** : |x| > 2.4 ou |θ| > 12° (≈ 0.2095 rad). **truncated** : 500 pas.
- **Score** : aléatoire ≈ 20 ; « résolu » ≈ 475+ (max 500). Dynamique déterministe, mais état initial aléatoire.

## 2.6 FrozenLake-v1 (exercice 2)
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

## 2.7 LunarLander-v3 (mission Eagle-1)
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

## 2.8 Reproductibilité
- `env.reset(seed=s)` fixe le générateur de l'environnement ; `env.action_space.seed(s)` celui de `.sample()`.
- SB3 : `ALGO(..., seed=s)` fixe numpy/torch/env. Deux runs à seed identique sont identiques en CPU ;
  **changer de seed change parfois beaucoup le résultat** → évaluer sur plusieurs seeds.
