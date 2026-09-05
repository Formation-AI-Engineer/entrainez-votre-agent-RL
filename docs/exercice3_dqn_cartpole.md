# Exercice 3 — Remplacez la Q-table par un cerveau neuronal (DQN)

## Objectif
Implémenter un **Deep Q-Network** sur `CartPole-v1` de deux manières :
1. **Manuellement avec PyTorch** pour comprendre les rouages (réseau de neurones, *Experience Replay*,
   *Target Network*) — la boucle d'entraînement est **fournie par le mentor** ;
2. **Avec Stable-Baselines3** pour voir comment une bibliothèque haut niveau accélère le développement.

Exercice guidé, vérifié avec le mentor.

## Prérequis (énoncé)
- Connaissance conceptuelle des réseaux de neurones et de PyTorch ; `stable-baselines3` installé ;
  exercices 1–2 terminés (apprécier la simplification apportée par SB3).

## Résultats attendus (énoncé)
- Classes `DQN` et `ReplayBuffer` fonctionnelles ; code instanciant un DQN et affichant son architecture.
- Exécution complète de la cellule d'entraînement DQN (boucle du mentor), progression des récompenses
  **tous les 50 épisodes**, **graphique final** des récompenses par épisode.
- Modèle **DQN SB3** entraîné sur **≥ 5 000 pas (25 000 mieux)**, **récompense moyenne évaluée sur 100
  épisodes**, **modèle sauvegardé** (`.zip`).

## Tâches

### 3.1 Définissez le réseau de neurones et le Replay Buffer (manuel)
- [ ] Notebook `notebooks/exercice3_cartpole_dqn.ipynb`
- [ ] Classe `DQN(nn.Module)` : `__init__(state_dim=4, action_dim=2, hidden=128)` avec couches `nn.Linear`
      ; `forward(x)` avec `F.relu` entre les couches, sortie = une Q-value par action
- [ ] Classe `ReplayBuffer(capacity)` : `collections.deque(maxlen=capacity)` ; `push(state, action, reward,
      next_state, done)` ; `sample(batch_size)` via `random.sample()` ; `__len__`
- [ ] Instancier un DQN et afficher son architecture (`print(model)`), tester un `forward` sur une
      observation `env.reset()` convertie en tenseur
- [ ] Bonus : `torchinfo`/comptage des paramètres ; expliquer pourquoi deux sorties (une Q par action) plutôt
      qu'une entrée (état, action)

### 3.2 Comprenez et assemblez la boucle d'entraînement DQN
- [ ] **Demander au mentor** le code de la boucle d'entraînement (cf. `points_mentor.md`) ; en attendant,
      s'appuyer sur le tutoriel DQN officiel PyTorch (même structure)
- [ ] Intégrer la boucle avec les classes 3.1 ; lire et commenter chaque bloc :
  - [ ] **sélection d'action** epsilon-greedy (decay exponentiel sur les pas)
  - [ ] **calcul des Q-values** : `policy_net(states).gather(1, actions.unsqueeze(1))`
  - [ ] **valeur cible** : `rewards + gamma * target_net(next_states).max(1)[0] * (1 - dones)`
  - [ ] **loss** (Huber / MSE) entre Q prédite et cible, puis **optimisation** (`zero_grad`, `backward`,
        éventuel clipping, `step`)
  - [ ] **mise à jour périodique** du `target_net` (`load_state_dict(policy_net.state_dict())`) → repérer la ligne
- [ ] Exécuter l'entraînement complet (ex. 300–500 épisodes) ; log tous les 50 épisodes ; courbe des
      récompenses par épisode (+ moyenne glissante) avec matplotlib
- [ ] Documenter en markdown : rôle de l'Experience Replay (décorrélation, réutilisation), du Target Network
      (stabilité de la cible), conversions de tenseurs (`FloatTensor`, `LongTensor`, `unsqueeze`, `gather`, `max(1)[0]`)

### 3.3 Entraînez et évaluez avec Stable-Baselines3
- [ ] `from stable_baselines3 import DQN` ; `from stable_baselines3.common.evaluation import evaluate_policy`
- [ ] `model = DQN("MlpPolicy", env, verbose=1, tensorboard_log="./logs/")`
- [ ] `model.learn(total_timesteps=25_000)` (rappel : **interactions**, pas épisodes)
- [ ] `mean_reward, std_reward = evaluate_policy(model, env, n_eval_episodes=100)` → afficher
- [ ] `model.save("models/dqn_cartpole")` puis `DQN.load(...)` et re-évaluer (vérifier la persistance)
- [ ] Visualiser la courbe `rollout/ep_rew_mean` dans TensorBoard (capture dans le notebook)
- [ ] Bonus : comparer 5 000 vs 25 000 vs 50 000 pas ; tester `PPO` sur CartPole (généralement plus rapide à
      converger) — première comparaison d'algorithmes avant la mission

### 3.4 Restitution
- [ ] Tableau comparatif **DQN manuel vs DQN SB3** : lignes de code, hyperparamètres exposés, temps
      d'entraînement, récompense moyenne, ce que SB3 cache (replay buffer, target net, exploration schedule,
      vec env, logging)
- [ ] Partager au mentor

## Points de vigilance (énoncé)
- Se concentrer sur `optimize_model()` : **`policy_net`** prédit les Q des actions prises, **`target_net`**
  estime la valeur max des états suivants ; la loss compare les deux.
- Gestion des **tenseurs** PyTorch : conversions et manipulations de forme.
- Le `target_net` est mis à jour **périodiquement** en copiant les poids du `policy_net`.
- **Distinguer** DQN manuel et DQN SB3 ; `total_timesteps` = nombre d'interactions avec l'environnement.
- DQN est **instable / sensible** : sur CartPole avec 25 000 pas et paramètres SB3 par défaut le score peut
  rester modeste ; ce n'est pas un bug — c'est une motivation pour l'étape 2 de la mission.

## Outils & ressources
- PyTorch (tutoriel DQN officiel), `collections.deque`, Gymnasium, SB3 (doc DQN, tutoriel SB3), Colab.

## Statut : À FAIRE (boucle d'entraînement à demander au mentor)
