# 1. Fondamentaux de l'apprentissage par renforcement

## 1.1 Trois paradigmes d'apprentissage
| Paradigme | Signal d'apprentissage | Exemple |
|-----------|------------------------|---------|
| Supervisé | étiquettes correctes fournies | classifier des images |
| Non supervisé | aucune étiquette, structure des données | clustering |
| **Renforcement** | **récompense** (scalaire, souvent retardée) obtenue par **interaction** | piloter un atterrisseur |

Spécificités du RL : pas de « bonne réponse » fournie, seulement une évaluation ; les actions
influencent les données futures (la distribution n'est pas i.i.d.) ; la récompense peut arriver **longtemps
après** l'action qui l'a causée (*credit assignment*) ; il faut **explorer** pour découvrir de meilleures actions.

## 1.2 La boucle agent–environnement
```
            action a_t
  Agent ───────────────► Environnement
    ▲                         │
    └── observation s_{t+1}, récompense r_{t+1} ◄──┘
```
À chaque **pas de temps** t : l'agent observe l'état sₜ, choisit une action aₜ, l'environnement renvoie
une récompense rₜ₊₁ et un nouvel état sₜ₊₁. Une suite de pas jusqu'à un état terminal est un **épisode**.
Dans Gymnasium : `obs, info = env.reset()` puis `obs, reward, terminated, truncated, info = env.step(action)`.

- **Observation vs état** : l'état est la situation complète ; l'observation est ce que l'agent voit. Dans
  nos environnements les deux coïncident (observabilité totale).
- **Récompense** : scalaire conçu par l'humain ; c'est **la** spécification de l'objectif (hypothèse de la
  récompense : tout but peut s'exprimer comme la maximisation d'une récompense cumulée).

## 1.3 Processus de décision markovien (MDP)
Un MDP est un tuple (S, A, P, R, γ) :
- **S** ensemble d'états, **A** ensemble d'actions ;
- **P(s'|s,a)** dynamique de transition (peut être stochastique : FrozenLake glissant) ;
- **R(s,a)** récompense attendue ;
- **γ ∈ [0,1[** facteur d'actualisation.

**Propriété de Markov** : le futur ne dépend que de l'état présent, pas de l'historique :
P(sₜ₊₁ | sₜ, aₜ) = P(sₜ₊₁ | s₀, a₀, …, sₜ, aₜ). L'état « résume » tout ce qui est utile. Pour CartPole,
[position, vitesse, angle, vitesse angulaire] est markovien ; la position seule ne le serait pas.

## 1.4 Retour et facteur d'actualisation
Le **retour** (return) à partir du pas t :
```
G_t = r_{t+1} + γ r_{t+2} + γ² r_{t+3} + … = Σ_k γ^k r_{t+k+1}
```
γ proche de 0 : agent myope ; γ proche de 1 : agent prévoyant. γ = 0.99 signifie qu'une récompense dans
100 pas compte encore pour 0.99¹⁰⁰ ≈ 37 % ; horizon effectif ≈ 1/(1−γ) = 100 pas. Pour LunarLander
(épisodes de 200–1 000 pas, récompense finale ±100), γ ∈ [0.99, 0.999].

## 1.5 Politique, fonctions de valeur, modèle
- **Politique** π(a|s) : comportement de l'agent. Déterministe (a = π(s)) ou stochastique.
- **Fonction de valeur d'état** V^π(s) = E[Gₜ | sₜ = s] : « combien vaut être ici en suivant π ».
- **Fonction de valeur d'action** Q^π(s,a) = E[Gₜ | sₜ = s, aₜ = a] : « combien vaut faire a ici puis suivre π ».
- **Modèle** : estimation de P et R. Nos algorithmes sont **model-free** (aucun modèle appris).

Politique optimale π* : celle qui maximise V en tout état. On a V*(s) = maxₐ Q*(s,a) et
π*(s) = argmaxₐ Q*(s,a) : **connaître Q* suffit pour agir de façon optimale** (idée de base du Q-Learning).

## 1.6 Équations de Bellman
Décomposition récursive du retour : Gₜ = rₜ₊₁ + γ Gₜ₊₁.
```
V^π(s)   = Σ_a π(a|s) Σ_{s'} P(s'|s,a) [ R + γ V^π(s') ]
Q*(s,a)  = Σ_{s'} P(s'|s,a) [ R + γ max_{a'} Q*(s',a') ]        (optimalité)
```
Tous les algorithmes de valeur (Q-Learning, DQN) sont des façons d'**approcher cette équation par
échantillonnage** : on remplace l'espérance par des transitions observées et on **bootstrappe** (on utilise
l'estimation courante de Q(s',·) comme cible).

## 1.7 Exploration vs exploitation
Exploiter = choisir la meilleure action connue ; explorer = en essayer d'autres pour éventuellement
trouver mieux. Stratégies :
- **ε-greedy** : action aléatoire avec probabilité ε, sinon argmax. ε décroît au fil de l'apprentissage
  (**decay**) : beaucoup d'exploration au début, peu à la fin. Utilisé en Q-Learning et DQN.
- **Stochasticité de la politique** + bonus d'**entropie** (`ent_coef`) : utilisé par PPO/A2C.
- En **évaluation**, on n'explore plus (`deterministic=True`, ε = 0).

## 1.8 Familles d'agents
| Famille | Ce qui est appris | Exemples | Espace d'action |
|---------|-------------------|----------|-----------------|
| **Value-based** | Q(s,a) ; politique implicite (argmax) | Q-Learning, DQN | discret |
| **Policy-based** | π(a|s) directement | REINFORCE | discret ou continu |
| **Actor-critic** | π (acteur) + V ou Q (critique) | A2C, PPO, SAC | discret ou continu |

Autres axes : **on-policy** (apprend à partir des données de la politique courante : PPO, A2C) vs
**off-policy** (peut réutiliser des données anciennes / d'une autre politique : Q-Learning, DQN, via le
replay buffer) ; **tabulaire** (table état×action : FrozenLake) vs **approximation de fonction** (réseau
de neurones : CartPole, LunarLander, où l'état est continu).

## 1.9 RL + Deep Learning
Quand l'état est continu ou immense, on ne peut pas stocker une table : on **approxime** Q ou π par un
réseau de neurones (entrée = observation, sortie = une valeur par action ou une distribution d'actions).
C'est le **Deep RL** (DQN 2013/2015 sur Atari, AlphaGo, robotique). Difficultés propres : cibles non
stationnaires, données corrélées, « triade mortelle » (bootstrap + approximation + off-policy) → d'où
les mécanismes de stabilisation vus au chapitre 4.

## 1.10 Ce que le projet illustre
- E1 : la boucle et les espaces ; l'agent aléatoire donne la **référence basse**.
- E2 : Bellman « à la main » dans une table.
- E3 : même idée avec un réseau ; pourquoi replay buffer + target net.
- Mission : choisir l'algorithme selon l'espace d'action, régler γ, ε, taille de réseau… et prouver une
  performance **statistiquement** solide (moyenne > 200, écart-type faible).
