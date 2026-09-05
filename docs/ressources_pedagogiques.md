# Ressources pédagogiques — Notes de visionnage

Deux vidéos sont fournies par l'énoncé. Objectif : constituer le **vocabulaire** et les **schémas
mentaux** mobilisés dans les exercices, le notebook de mission et la soutenance.

## R1 — DeepMind x UCL RL Lecture Series : *Introduction to Reinforcement Learning*

### Ce que l'énoncé attend
Comprendre ce qu'est le RL, comment un agent apprend par interaction, la **formalisation du problème
de l'IA**, les **composants d'un agent** (état, politique, fonction de valeur, modèle), les **types
d'agents** (value-based, policy-based, actor-critic), la **récompense cumulative** comme définition de
l'objectif, la **propriété de Markov** et les **MDP**, la synergie **RL + Deep Learning**.

### Tâches
- [ ] Visionner la vidéo (lien dans la page OpenClassrooms de la ressource)
- [ ] Rédiger ci-dessous une fiche de notes (définitions + schéma boucle agent/environnement)
- [ ] Relier chaque concept à son usage dans le projet (tableau ci-dessous)

### Notes (à compléter)
| Concept | Définition (mes mots) | Où il apparaît dans le projet |
|---------|-----------------------|-------------------------------|
| Observation / état | | `env.reset()`, `obs` de `env.step()` (E1) |
| Action | | `env.action_space.sample()` (E1), `argmax` Q (E2) |
| Récompense / return cumulé | | `total_reward` (E1), `gamma` (E2) |
| Politique | | epsilon-greedy (E2), `MlpPolicy` (E3, M) |
| Fonction de valeur (V, Q) | | Q-table (E2), Q-network (E3) |
| Modèle | | absent : méthodes *model-free* |
| Propriété de Markov / MDP | | FrozenLake = MDP fini (E2) |
| Exploration vs exploitation | | epsilon + decay (E2), `exploration_fraction` (M) |
| Value-based / policy-based / actor-critic | | DQN vs PPO/A2C (M) |
| RL + Deep Learning | | DQN (E3), SB3 (M) |

## R2 — *Reinforcement Learning with Stable Baselines 3 — Introduction*

### Ce que l'énoncé attend
Prendre en main **SB3** : environnement, agent, observation, action, *step* ; **espaces d'action discrets
vs continus** ; **PyTorch** comme backend ; créer et interagir avec des environnements **Gymnasium** ;
appliquer rapidement **A2C** ou **PPO** ; comprendre que **l'ingénierie de l'environnement** est cruciale
pour la performance.

### Tâches
- [ ] Visionner la vidéo
- [ ] Noter le squelette SB3 (`model = ALGO("MlpPolicy", env)` → `learn` → `evaluate_policy` → `save/load`)
- [ ] Noter la règle de choix d'algorithme selon l'espace d'action (reprise dans la mission :
      PPO pour continu, DQN pour discret — PPO fonctionne aussi en discret)
- [ ] Noter les wrappers utiles (`Monitor`, `DummyVecEnv`, `RecordVideo`) et le rôle de `tensorboard_log`

### Notes (à compléter)
- Squelette SB3 :
- Discret vs continu :
- Ingénierie de l'environnement (reward shaping, normalisation, wrappers) :

## Statut : À FAIRE
