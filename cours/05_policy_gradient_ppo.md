# 5. Méthodes de politique : gradient de politique, A2C, PPO

## 5.1 Pourquoi apprendre la politique directement ?
Les méthodes de valeur (DQN) déduisent la politique d'un `argmax` : elles ne s'appliquent qu'à des
actions **discrètes** et produisent des politiques déterministes. Les méthodes **policy-based**
paramètrent directement π_θ(a|s) (softmax sur les actions discrètes, gaussienne pour le continu) et
montent le gradient de la performance J(θ) = E[G₀].

**Théorème du gradient de politique** :
```
∇J(θ) = E[ Σ_t ∇log π_θ(a_t|s_t) · G_t ]        (REINFORCE)
```
Intuition : augmenter la probabilité des actions suivies d'un bon retour, diminuer celles suivies d'un
mauvais. Problème : la variance de Gₜ est énorme → apprentissage lent et bruité.

## 5.2 Acteur-critique et avantage
On remplace Gₜ par l'**avantage** A(s,a) = Q(s,a) − V(s) (« cette action est-elle meilleure que la
moyenne en cet état ? ») estimé grâce à un **critique** V_φ(s) appris en parallèle (réseau partagé ou
séparé). L'acteur = π_θ, le critique = V_φ.
- **A2C** (*Advantage Actor-Critic*, synchrone) : collecte `n_steps` pas dans `n_envs` environnements
  parallèles, calcule les avantages, une mise à jour de gradient, on jette les données (**on-policy**).
- **GAE** (*Generalized Advantage Estimation*, paramètre `gae_lambda`) : compromis biais/variance entre
  TD(0) (λ = 0, biais) et Monte-Carlo (λ = 1, variance). Typique : 0.95–0.98.

## 5.3 PPO (Proximal Policy Optimization)
Défaut de A2C : un pas de gradient trop grand peut détruire la politique. PPO limite le changement de
politique à chaque mise à jour via un objectif **clippé** sur le ratio de probabilités
r(θ) = π_θ(a|s) / π_θold(a|s) :
```
L_clip(θ) = E[ min( r(θ)·Â ,  clip(r(θ), 1−ε, 1+ε)·Â ) ]          ε = clip_range ≈ 0.2
L_total   = L_clip − c_vf · (V_φ − V_cible)² + c_ent · H(π_θ)
```
- Le `min`/`clip` retire l'incitation à s'éloigner de plus de ±20 % de l'ancienne politique.
- Le terme de **valeur** (`vf_coef`) entraîne le critique ; le bonus d'**entropie** (`ent_coef`) maintient
  de l'exploration (important sur LunarLander : 0.01).
- Plusieurs **époques** (`n_epochs`) de mini-batchs (`batch_size`) sur le même lot de `n_steps × n_envs`
  transitions → meilleure efficacité que A2C tout en restant stable. C'est l'algorithme « par défaut » du
  RL moderne (robuste, peu sensible aux hyperparamètres, discret et continu).

## 5.4 Hyperparamètres PPO (SB3)
| Paramètre | Défaut | Sens / conseil LunarLander |
|-----------|--------|----------------------------|
| `n_steps` | 2048 | pas collectés **par environnement** avant une mise à jour (1024 avec 16 envs) |
| `batch_size` | 64 | mini-batch ; `n_steps × n_envs` doit en être un multiple |
| `n_epochs` | 10 | passes sur le lot (4 sur LunarLander) |
| `learning_rate` | 3e-4 | peut être un *schedule* (décroissance linéaire) |
| `gamma` | 0.99 | 0.999 sur LunarLander (récompense finale lointaine) |
| `gae_lambda` | 0.95 | 0.98 |
| `clip_range` | 0.2 | rayon de confiance |
| `ent_coef` | 0.0 | 0.01 pour explorer |
| `vf_coef` | 0.5 | poids du critique |
| `max_grad_norm` | 0.5 | clipping |
| `n_envs` (`make_vec_env`) | 1 | 8–16 envs parallèles accélèrent et décorrèlent |

Budget typique pour dépasser 200 : ≈ 1 M de pas (quelques dizaines de minutes en CPU avec 16 envs).

## 5.5 DQN ou PPO pour Eagle-1 ?
| Critère | DQN | PPO |
|---------|-----|-----|
| Espace d'action | discret uniquement | discret **et** continu |
| Données | off-policy, replay → efficace en échantillons | on-policy, jette les données → plus de pas |
| Stabilité | capricieux (seeds, effondrements) | robuste |
| Temps CPU | 1 env, mises à jour fréquentes | envs parallèles, très efficace en temps mur |
| Politique | déterministe (argmax) | stochastique (déterministe en éval) |
| Règle de l'énoncé | **actions discrètes → DQN** | actions continues → PPO |

Conclusion attendue dans le notebook : LunarLander-v3 est discret → DQN conforme à l'énoncé ; PPO est une
alternative légitime (fonctionne en discret) à tester en baseline ; l'un des deux est retenu **sur
résultats** et justifié. Les deux atteignent > 200 avec de bons hyperparamètres.
