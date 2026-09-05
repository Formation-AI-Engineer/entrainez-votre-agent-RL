# 6. Stable-Baselines3 en pratique

## 6.1 Le squelette universel
```python
import gymnasium as gym
from stable_baselines3 import DQN, PPO, A2C
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor

env = Monitor(gym.make("LunarLander-v3"))                       # Monitor = stats par épisode
model = DQN("MlpPolicy", env, verbose=1, seed=0, tensorboard_log="logs/")
model.learn(total_timesteps=200_000, tb_log_name="dqn_baseline", progress_bar=True)
mean_r, std_r = evaluate_policy(model, env, n_eval_episodes=100, deterministic=True)
model.save("models/dqn_baseline")                                # -> .zip (poids + hyperparamètres)
model = DQN.load("models/dqn_baseline", env=env)                 # rechargement
action, _state = model.predict(obs, deterministic=True)         # inférence (API, GUI)
```
- `"MlpPolicy"` : réseau dense pour observations vectorielles (`"CnnPolicy"` pour des images).
- `total_timesteps` : **nombre de pas d'environnement** cumulés (tous envs confondus), pas d'épisodes.
  LunarLander ≈ 200–1 000 pas/épisode → 500 000 pas ≈ 1 000–2 500 épisodes.
- `predict` renvoie `(action, state)` ; `state` sert aux politiques récurrentes (ignoré ici). L'observation
  peut être un vecteur (8,) ou un batch (n, 8).
- `deterministic=True` en évaluation/inférence : argmax (DQN) ou mode de la distribution (PPO).

## 6.2 Environnements vectorisés
```python
vec_env = make_vec_env("LunarLander-v3", n_envs=16, seed=0)     # DummyVecEnv (séquentiel, même process)
model = PPO("MlpPolicy", vec_env, n_steps=1024, batch_size=64)
```
`SubprocVecEnv` parallélise sur plusieurs processus (utile pour PPO en CPU multi-cœur). DQN utilise
généralement 1 env. Les VecEnv ont une API un peu différente (`reset()` renvoie seulement obs ; auto-reset).

## 6.3 Callbacks : sauvegarder le meilleur, ne pas perdre le travail
```python
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback

eval_cb = EvalCallback(Monitor(gym.make("LunarLander-v3")), best_model_save_path="models/run1/",
                       log_path="eval/run1/", eval_freq=10_000, n_eval_episodes=20, deterministic=True)
ckpt_cb = CheckpointCallback(save_freq=50_000, save_path="models/run1/ckpt/", name_prefix="dqn")
model.learn(500_000, callback=[eval_cb, ckpt_cb])
```
- `EvalCallback` évalue périodiquement sur un env **séparé** et sauvegarde `best_model.zip` → indispensable
  avec DQN, dont la performance peut s'effondrer après un pic.
- `StopTrainingOnRewardThreshold(reward_threshold=200)` (à donner à `EvalCallback` via `callback_on_new_best`)
  arrête dès l'objectif atteint.
- `CheckpointCallback` : reprise après interruption (`DQN.load(ckpt, env)` puis `learn(reset_num_timesteps=False)`).

## 6.4 TensorBoard : lire les courbes
`uv run tensorboard --logdir logs` → http://localhost:6006. Un dossier par run (`tb_log_name` + suffixe).

| Courbe | Signification | Ce qu'on veut voir |
|--------|---------------|--------------------|
| `rollout/ep_rew_mean` | récompense moyenne des 100 derniers épisodes (via `Monitor`) | monter vers > 200 et **se stabiliser** |
| `rollout/ep_len_mean` | longueur moyenne d'épisode | LunarLander : descendre vers 200–400 (se pose) plutôt que 1000 (plane) |
| `rollout/exploration_rate` (DQN) | ε courant | atteint `exploration_final_eps` à `exploration_fraction × total` |
| `train/loss` (DQN) | erreur TD | pas forcément décroissante (cibles mobiles) ; explosion = problème |
| `train/entropy_loss` (PPO) | −entropie de π | remonte vers 0 quand la politique se fige |
| `train/approx_kl`, `clip_fraction` (PPO) | ampleur des mises à jour | KL ≈ 0.01–0.02 ; clip_fraction 0.1–0.3 |
| `train/explained_variance` (PPO) | qualité du critique | tendre vers 1 |
| `time/fps` | vitesse | pour planifier |

Comparer plusieurs runs = les cocher dans TensorBoard ; lisser (`Smoothing`) pour voir les tendances.
Exporter en CSV (menu ⋯ d'une courbe) pour le notebook / le tableau de bord.

## 6.5 Personnaliser
- `policy_kwargs=dict(net_arch=[256, 256])` (DQN) ; PPO : `dict(net_arch=dict(pi=[64, 64], vf=[64, 64]))`,
  `activation_fn=torch.nn.ReLU`.
- `learning_rate=lambda progress: 3e-4 * progress` (schedule linéaire ; `progress` va de 1 à 0).
- `model.get_parameters()`, `model.policy` (module PyTorch) → inspecter, exporter, calculer les Q-values :
  `model.q_net(torch.as_tensor(obs).unsqueeze(0))` (DQN) ou `model.policy.get_distribution(obs)` (PPO)
  pour le tableau de bord « décisions de l'IA ».
- `model.set_env(new_env)` puis `learn` : fine-tuning (ex. avec vent).

## 6.6 Pièges courants
- Oublier `Monitor` → `ep_rew_mean` absent.
- Évaluer sur l'env d'entraînement vectorisé → utiliser un env d'évaluation séparé.
- Comparer des runs à `total_timesteps` différents ou seeds différents sans le dire.
- Sauvegarder le **dernier** modèle au lieu du **meilleur**.
- `render_mode="human"` dans un script → rien ne s'affiche en headless ; utiliser `rgb_array`.
- Charger un modèle DQN avec `PPO.load` (fichiers .zip non interchangeables) → stocker l'algo dans un
  fichier de métadonnées à côté du modèle.
