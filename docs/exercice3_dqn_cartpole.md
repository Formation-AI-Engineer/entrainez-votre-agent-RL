# Exercice 3 — Remplacez la Q-table par un cerveau neuronal (DQN)

## Objectif
Implémenter un **Deep Q-Network** sur `CartPole-v1` de deux manières :
1. **manuellement avec PyTorch**, pour comprendre les rouages (réseau de neurones, *Experience Replay*,
   *Target Network*) — la boucle d'entraînement est **fournie par le mentor** ;
2. **avec Stable-Baselines3**, pour voir comment une bibliothèque haut niveau accélère le développement.

Exercice entièrement guidé, vérifié avec le mentor.

## Prérequis (énoncé)
- Connaissance conceptuelle des réseaux de neurones et de PyTorch ; `stable-baselines3` installé ;
  exercices 1–2 terminés.

## Résultats attendus (énoncé)
- Étape 1 : classes `DQN` et `ReplayBuffer` fonctionnelles ; code instanciant un DQN et **affichant son
  architecture**.
- Étape 2 : exécution complète de la cellule d'entraînement (boucle du mentor), progression des
  récompenses **tous les 50 épisodes**, **graphique final** des récompenses par épisode.
- Étape 3 : modèle **DQN SB3** entraîné sur **≥ 5 000 pas (25 000 mieux)**, **récompense moyenne évaluée
  sur 100 épisodes**, **modèle sauvegardé** (`.zip`).

## Tâches

### 3.1 Définissez le réseau de neurones et le Replay Buffer
- [x] Notebook `notebooks/exercice3_cartpole_dqn.ipynb` (autonome, exécuté avec sorties)
- [x] Classe `DQN(nn.Module)` : couches `nn.Linear` dans `__init__` (4 → 128 → 128 → 2), `forward` avec
      `F.relu` entre les couches
- [x] Classe `ReplayBuffer` : `collections.deque(maxlen=capacity)`, `push`, `sample` (`random.sample`),
      `__len__`
- [x] Instancier un DQN, afficher son architecture (`print`), compter les paramètres (17 410) et tester un
      `forward` sur une observation réelle
- [x] Démonstration du replay buffer : 5 transitions poussées dans une mémoire de capacité 3, puis tirage

### 3.2 Comprenez et assemblez la boucle d'entraînement DQN
> Code **fourni par le mentor** (message du 23/09/2026), comme le prévoit l'énoncé.
- [x] Boucle intégrée avec les classes `DQN` et `ReplayBuffer` de la tâche 3.1 (les redéfinitions du
      message sont donc écartées)
- [x] Réseau cible (`target_net`), optimiseur `AdamW`, perte de Huber, écrêtage des gradients
- [x] Exécution complète : 600 épisodes, environ 2 minutes ; moyenne des 50 derniers épisodes de **11 à
      133** (plateau à partir de l'épisode 350)
- [x] Progression affichée tous les 50 épisodes
- [x] Graphique final : récompense par épisode + moyenne mobile sur 50 épisodes
- [x] Points repérés et commentés : sélection d'action epsilon-greedy, `policy_net(...).gather(1, actions)`,
      cible via `target_net(...).max(1)[0]`, perte, optimisation, copie des poids tous les 10 épisodes
- [x] **Deux corrections apportées au code du mentor**, signalées en commentaire :
  - la valeur future n'est coupée que sur `terminated` (le code coupait sur `terminated or truncated`) ;
  - graines fixées (`env.reset(seed=…)`, `action_space.seed(…)`) pour un entraînement reproductible

### 3.3 Entraînez et évaluez avec Stable-Baselines3
- [x] `from stable_baselines3 import DQN as SB3DQN` (alias : la classe `DQN` manuelle existe déjà) ;
      `evaluate_policy` et `Monitor`
- [x] `model = SB3DQN("MlpPolicy", ENV_ID, verbose=1, tensorboard_log="../logs/", seed=SEED)`
- [x] `model.learn(total_timesteps=25_000, log_interval=50)` → ≈ 1 600 épisodes, 39 s sur CPU
- [x] `evaluate_policy(model, eval_env, n_eval_episodes=100)` → **22,7 ± 4,0** (hyperparamètres par défaut)
- [x] `model.save("../models/dqn_cartpole")` → `dqn_cartpole.zip` (97 Ko, dossier non versionné)
- [x] Second entraînement à budget égal avec les hyperparamètres CartPole de *RL Baselines3 Zoo*
      (`learning_rate=2.3e-3`, `target_update_interval=10`, `train_freq=256`, `gradient_steps=128`,
      `net_arch=[256, 256]`) → **198,4 ± 22,1** contre 22,7 ± 4,0 ; modèle `dqn_cartpole_tuned.zip`
- [x] Courbes `rollout/ep_rew_mean` des deux entraînements tracées dans le notebook (relues dans les
      journaux TensorBoard via `EventAccumulator`) ; runs nommés `DQN_defaut` et `DQN_regle`

### Vérification
- [ ] Partager le notebook au mentor (fichier `.ipynb` exécuté, sorties visibles)

## Points de vigilance (énoncé)
- Se concentrer sur `optimize_model()` : **`policy_net`** prédit les Q des actions prises, **`target_net`**
  estime la valeur maximale des états suivants ; la perte compare les deux.
- Gestion des **tenseurs** PyTorch : conversions (`torch.FloatTensor`, `torch.LongTensor`) et formes
  (`unsqueeze(1)`, `gather(1, ...)`, `max(1)[0]`).
- Le `target_net` est mis à jour **périodiquement** en copiant les poids du `policy_net`.
- **Distinguer** le DQN manuel et le DQN de SB3.
- `total_timesteps` = nombre d'**interactions** avec l'environnement, pas d'épisodes.

## Outils & ressources
- PyTorch (tutoriel DQN officiel), `collections.deque`, Gymnasium, SB3 (doc DQN, tutoriel SB3).

## Statut : TERMINÉ (reste : partage du notebook au mentor)
