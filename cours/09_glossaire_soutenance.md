# 9. Glossaire et questions de soutenance

## 9.1 Glossaire FR / EN
| Terme | Définition courte |
|-------|-------------------|
| Agent | l'entité qui décide (la politique + ce qu'elle apprend) |
| Environnement (*environment*) | le simulateur : reçoit une action, renvoie observation + récompense |
| État / observation (*state / observation*) | description de la situation ; observation = ce que voit l'agent |
| Action | décision prise à chaque pas ; espace `Discrete` ou `Box` |
| Récompense (*reward*) | scalaire reçu après chaque action ; définit l'objectif |
| Retour (*return*) Gₜ | somme actualisée des récompenses futures |
| Facteur d'actualisation γ (*discount*) | poids du futur (0.99 = horizon ≈ 100 pas) |
| Épisode | séquence reset → fin (`terminated` ou `truncated`) |
| Pas de temps (*timestep*) | une interaction ; `total_timesteps` compte les pas |
| Politique π (*policy*) | s → a (ou distribution sur a) |
| Fonction de valeur V / Q (*value function*) | retour espéré depuis un état / une paire état-action |
| Modèle (*model*) | estimation des transitions/récompenses ; absent en *model-free* |
| MDP | formalisme (S, A, P, R, γ) avec propriété de Markov |
| Propriété de Markov | le futur ne dépend que de l'état présent |
| Bellman | équation récursive V(s) = E[r + γ V(s')] ; base du bootstrap |
| Bootstrap | utiliser sa propre estimation (Q(s',·)) comme cible |
| Différence temporelle (TD) | erreur r + γ V(s') − V(s) |
| Exploration / exploitation | essayer du nouveau vs faire le meilleur connu |
| ε-greedy | aléatoire avec proba ε, sinon argmax ; ε décroît (*decay*) |
| On-policy / off-policy | apprend de la politique courante (PPO) / de n'importe quelles données (DQN) |
| Value-based / policy-based / actor-critic | apprend Q / apprend π / les deux |
| Q-Learning | TD off-policy tabulaire avec `max` sur s' |
| Q-table | tableau |S|×|A| des valeurs Q |
| DQN | Q-Learning avec réseau de neurones + replay buffer + target network |
| Experience replay | tampon de transitions échantillonné aléatoirement |
| Target network | copie figée du réseau pour calculer des cibles stables |
| Gradient de politique (*policy gradient*) | monter ∇J(θ) = E[∇log π · A] |
| Avantage A(s,a) | Q(s,a) − V(s) |
| GAE | estimateur d'avantage à paramètre λ |
| PPO | policy gradient avec ratio clippé (stable, discret et continu) |
| A2C | acteur-critique synchrone |
| Entropie (`ent_coef`) | bonus favorisant des politiques moins déterministes (exploration) |
| MlpPolicy | politique = perceptron multicouche |
| VecEnv | plusieurs environnements en parallèle |
| Monitor | wrapper qui journalise récompense/longueur d'épisode |
| `evaluate_policy` | moyenne ± σ sur n épisodes, sans exploration |
| Reward shaping | récompense intermédiaire façonnée pour guider (LunarLander) |
| Sparse reward | récompense rare (FrozenLake : 1 à l'arrivée) |
| Seed | graine aléatoire ; fixe la reproductibilité |
| Sim-to-real | écart simulateur → réalité (limite à mentionner) |

## 9.2 Questions probables et réponses courtes
**Pourquoi le RL plutôt que du supervisé pour Eagle-1 ?** Pas de jeu d'étiquettes « bonne commande moteur
à chaque instant » ; on a un simulateur et un objectif (poser sans crash, peu de carburant) → apprendre par
essais-erreurs à maximiser une récompense qui encode cet objectif.

**Que contient l'observation ? l'action ?** 8 valeurs (x, y, vx, vy, angle, vitesse angulaire, 2 contacts) ;
4 actions discrètes (rien, latéral gauche, principal, latéral droit).

**Pourquoi DQN (ou PPO) ?** Espace d'action discret → DQN conforme à l'énoncé ; PPO fonctionne aussi en
discret, plus stable, on-policy avec envs parallèles. Choix arbitré sur la baseline et la stabilité.

**Que fait le replay buffer ? le target network ?** Décorréler les échantillons et réutiliser les données ;
stabiliser la cible de régression.

**Pourquoi 200 ?** Seuil officiel « résolu » de LunarLander : atterrissage réussi (+100) avec peu de
carburant et une trajectoire propre. Un crash coûte −100.

**Comment prouvez-vous la stabilité ?** 100 épisodes d'évaluation déterministes, moyenne + écart-type, taux
de succès, histogramme ; plusieurs seeds ; meilleur checkpoint via `EvalCallback`.

**Quel rôle a γ ?** Poids des récompenses futures ; trop bas → l'agent plane sans oser se poser (le +100
est loin) ; ici 0.99–0.999.

**Comment avez-vous optimisé ?** Un hyperparamètre à la fois à seed fixe, journal d'expériences, TensorBoard ;
Optuna en complément ; validation multi-seeds de la configuration finale.

**Pourquoi la logique RL côté API ?** Un seul chargement du modèle, séparation des responsabilités,
frontend interchangeable, testabilité, sécurité (le modèle n'est pas distribué au client).

**Limites ?** Simulation 2D simplifiée (sim-to-real), pas de vent par défaut (robustesse à tester avec
`enable_wind`), DQN sensible aux seeds, récompense façonnée par l'environnement (pas par AstroDynamics),
pas de garantie formelle de sécurité.

**Pistes ?** Double/Dueling DQN, PPO avec normalisation, version continue (`continuous=True` + PPO/SAC),
domaine randomisé (gravité, vent), contrainte explicite sur le carburant, distillation vers un contrôleur
embarquable.

**Exercices : différence Q-Learning / DQN ?** Table vs réseau ; mise à jour ponctuelle vs descente de
gradient sur mini-batchs ; DQN ajoute replay + target net pour compenser l'instabilité de l'approximation.

**`total_timesteps` = épisodes ?** Non : pas d'environnement. 25 000 pas CartPole ≈ 100–500 épisodes selon
la performance.
