# 4. Deep Q-Network (DQN)

## 4.1 De la table au réseau
On remplace Q(s,a) par un réseau Q_θ(s) qui prend l'**observation** en entrée et sort **une Q-value par
action** (2 pour CartPole, 4 pour LunarLander). Avantages : états continus, généralisation entre états
proches. La règle de mise à jour devient une **descente de gradient** sur l'erreur TD :
```
L(θ) = E[ ( r + γ · max_a' Q_θ⁻(s',a') − Q_θ(s,a) )² ]      (MSE, ou Huber pour la robustesse)
```
avec θ⁻ les poids d'un **réseau cible** figé (voir 4.3).

```python
class DQN(nn.Module):
    def __init__(self, state_dim, action_dim, hidden=128):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.out = nn.Linear(hidden, action_dim)
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.out(x)                   # Q-values, pas de softmax
```

## 4.2 Experience Replay
Stocker les transitions (s, a, r, s', done) dans un tampon circulaire (`deque(maxlen=capacity)`) et
entraîner sur des **mini-batchs tirés au hasard**.
- Casse la **corrélation temporelle** des échantillons consécutifs (SGD suppose des données i.i.d.).
- **Réutilise** chaque expérience plusieurs fois (efficacité en données) → possible car Q-Learning est
  off-policy.
- Hyperparamètres : `buffer_size` (10⁴–10⁶), `batch_size` (32–256), `learning_starts` (remplir avant
  d'apprendre).
```python
class ReplayBuffer:
    def __init__(self, capacity): self.buffer = deque(maxlen=capacity)
    def push(self, *transition): self.buffer.append(transition)
    def sample(self, batch_size): return random.sample(self.buffer, batch_size)
    def __len__(self): return len(self.buffer)
```

## 4.3 Target Network
La cible r + γ max Q(s',·) dépend des mêmes poids que l'on modifie → cible **mobile**, instabilité. On
calcule la cible avec une **copie figée** `target_net`, recopiée depuis `policy_net` tous les N pas
(`target_update_interval`, ou mise à jour douce « Polyak » avec `tau`).
```python
target_net.load_state_dict(policy_net.state_dict())   # la ligne à repérer dans la boucle
```

## 4.4 La fonction `optimize_model()` décortiquée
```python
states, actions, rewards, next_states, dones = zip(*buffer.sample(batch_size))
states      = torch.FloatTensor(np.array(states))          # (B, 4)
actions     = torch.LongTensor(actions).unsqueeze(1)       # (B, 1)  indices → LongTensor
rewards     = torch.FloatTensor(rewards)                   # (B,)
next_states = torch.FloatTensor(np.array(next_states))     # (B, 4)
dones       = torch.FloatTensor(dones)                     # (B,)  1.0 si terminal

q_values = policy_net(states).gather(1, actions).squeeze(1)      # Q(s,a) des actions prises  (B,)
with torch.no_grad():
    next_q = target_net(next_states).max(1)[0]                   # max_a' Q⁻(s',a')           (B,)
    target = rewards + gamma * next_q * (1 - dones)              # 0 bootstrap si terminal

loss = F.smooth_l1_loss(q_values, target)                        # Huber
optimizer.zero_grad(); loss.backward()
torch.nn.utils.clip_grad_norm_(policy_net.parameters(), 10)      # optionnel
optimizer.step()
```
- `gather(1, actions)` sélectionne, dans la matrice (B, n_actions), la colonne de l'action jouée.
- `max(1)[0]` : `max` sur la dimension actions renvoie (valeurs, indices) ; on garde les valeurs.
- `unsqueeze(1)` transforme (B,) en (B, 1) pour `gather`.
- `(1 - dones)` : ne pas bootstrapper après `terminated` (mais **bootstrapper après `truncated`**, subtilité
  souvent ignorée dans les tutoriels ; SB3 la gère).

## 4.5 Boucle d'entraînement (structure fournie par le mentor)
```
pour chaque épisode :
    s = reset
    tant que non fini :
        a = ε-greedy(policy_net, s, ε)         # ε décroît par pas (exponentiel) ou par épisode
        s', r, terminated, truncated = step(a)
        buffer.push(s, a, r, s', terminated)
        s = s'
        si len(buffer) ≥ batch_size : optimize_model()
        tous les N pas : target_net ← policy_net
    log tous les 50 épisodes ; courbe des récompenses à la fin
```

## 4.6 Pourquoi DQN est capricieux
- **Triade mortelle** : bootstrap + approximation de fonction + off-policy → divergence possible.
- **Surestimation** du `max` (biais optimiste) → **Double DQN** (SB3 : non par défaut ; `DQN` de SB3 est
  vanilla, Double/Dueling existent dans `sb3-contrib`/`QR-DQN`).
- Très sensible aux hyperparamètres et aux seeds ; les courbes peuvent monter puis **s'effondrer** →
  garder le **meilleur checkpoint** (`EvalCallback`), pas le dernier.
- Récompense +1/pas sur CartPole : Q croît vers 1/(1−γ) = 100 (γ = 0.99) → veiller à l'échelle des cibles.

## 4.7 DQN dans Stable-Baselines3
```python
from stable_baselines3 import DQN
from stable_baselines3.common.evaluation import evaluate_policy
model = DQN("MlpPolicy", env, verbose=1, tensorboard_log="./logs/")
model.learn(total_timesteps=25_000)           # nombre d'INTERACTIONS (pas), pas d'épisodes
mean_r, std_r = evaluate_policy(model, env, n_eval_episodes=100)
model.save("dqn_cartpole"); model = DQN.load("dqn_cartpole", env=env)
```
Valeurs par défaut (SB3 2.x) et leur sens :

| Paramètre | Défaut | Rôle |
|-----------|--------|------|
| `learning_rate` | 1e-4 | pas de l'optimiseur Adam |
| `buffer_size` | 1 000 000 | taille du replay buffer |
| `learning_starts` | 100 | pas collectés avant la première mise à jour |
| `batch_size` | 32 | taille du mini-batch |
| `gamma` | 0.99 | actualisation |
| `train_freq` / `gradient_steps` | 4 / 1 | 1 mise à jour tous les 4 pas ; `-1` = autant que de pas collectés |
| `target_update_interval` | 10 000 | copie vers le target net (en pas d'env) |
| `tau` | 1.0 | copie dure (< 1 : Polyak) |
| `exploration_fraction` | 0.1 | fraction de `total_timesteps` pendant laquelle ε décroît linéairement |
| `exploration_initial_eps` / `final_eps` | 1.0 / 0.05 | bornes d'ε |
| `max_grad_norm` | 10 | clipping du gradient |
| `policy_kwargs=dict(net_arch=[64, 64])` | [64, 64] | architecture du MLP |

Ces défauts viennent d'Atari : sur LunarLander, `target_update_interval=10 000` et `exploration_fraction=0.1`
sont souvent trop conservateurs → c'est tout l'objet de la mission étape 2 (chapitre 7).

## 4.8 Manuel vs SB3 : ce que la bibliothèque cache
Replay buffer optimisé, target net, schedule d'ε, gestion `terminated`/`truncated`, vectorisation des
environnements, logging TensorBoard, sauvegarde/chargement, seeds, `evaluate_policy`. Coût : moins de
contrôle fin (mais `policy_kwargs`, callbacks et sous-classement restent possibles).
