# Fiche de suivi — Projet 11

**Sujet** : Entraînez votre agent RL — Pilote automatique de l'atterrisseur lunaire **Eagle-1**
**Finalité** : 3 exercices guidés (CartPole, FrozenLake, DQN) + une **mission** : agent SB3 sur
`LunarLander-v3` dépassant **200 de récompense moyenne**, exposé via **API + GUI + tableau de bord**.
**Structure officielle** : 2 ressources vidéo + 3 exercices + 1 mission (3 étapes) + livrables/bilan,
plus une **étape 0** de préparation d'environnement.
**Entreprise fictive** : AstroDynamics (ingénieur ML junior spécialisé RL).
**Dépôt** : `git@github.com:Formation-AI-Engineer/entrainez-votre-agent-RL.git` (branche `main`).

## Documents du projet

| Document | Description |
|----------|-------------|
| [`contexte_general.md`](contexte_general.md) | Contexte, organisation, mission, livrables, stack, vigilance |
| [`points_mentor.md`](points_mentor.md) | Problèmes, contraintes, écarts & questions à présenter au mentor |
| [`etape0_preparation_environnement.md`](etape0_preparation_environnement.md) | Environnement uv (Gymnasium + Box2D + SB3 + PyTorch CPU) + structure |
| [`ressources_pedagogiques.md`](ressources_pedagogiques.md) | Notes de visionnage des 2 vidéos (DeepMind x UCL, SB3) |
| [`exercice1_blocs_construction_rl.md`](exercice1_blocs_construction_rl.md) | CartPole : espaces + boucle observation → action → récompense (politique aléatoire) |
| [`exercice2_qlearning_frozenlake.md`](exercice2_qlearning_frozenlake.md) | FrozenLake : Q-table NumPy, boucle Q-Learning epsilon-greedy, évaluation |
| [`exercice3_dqn_cartpole.md`](exercice3_dqn_cartpole.md) | CartPole : DQN manuel PyTorch (réseau, replay buffer, target net) + DQN SB3 |
| [`mission_etape1_baseline_lunarlander.md`](mission_etape1_baseline_lunarlander.md) | LunarLander-v3 : exploration + agent de référence (paramètres par défaut) |
| [`mission_etape2_optimisation_hyperparametres.md`](mission_etape2_optimisation_hyperparametres.md) | Expériences TensorBoard, un hyperparamètre à la fois → > 200 stable |
| [`mission_etape3_api_gui_dashboard.md`](mission_etape3_api_gui_dashboard.md) | API FastAPI `/play`, GUI Streamlit, tableau de bord, vidéo |
| [`livrables_bilan.md`](livrables_bilan.md) | Packaging des livrables, nommage, autoévaluation, session de bilan |
| [`../cours/README.md`](../cours/README.md) | Cours de synthèse (9 chapitres) : théorie RL, environnements, algorithmes, SB3, tuning, déploiement, soutenance |

## Livrables

| Livrable | Activité | Statut |
|----------|----------|--------|
| `pyproject.toml` + env virtuel uv (Gymnasium/Box2D/SB3/PyTorch CPU) | 0 | [x] |
| Structure de dossiers + `.gitignore` + `README.md` initial + premier commit | 0 | [x] |
| Notes des 2 ressources vidéo (concepts → vocabulaire de soutenance) | R1–R2 | [ ] |
| Notebook exercice 1 : espaces CartPole + 10 épisodes aléatoires | E1 | [x] |
| Notebook exercice 2 : Q-table (16, 4) + Q-Learning + taux de réussite sur 100 épisodes | E2 | [ ] |
| Notebook exercice 3 : classes `DQN` + `ReplayBuffer`, boucle DQN (mentor) + courbe, DQN SB3 ≥ 25 000 pas + `dqn_cartpole.zip` | E3 | [ ] |
| Notebook exercices partagé au mentor (ipynb / lien Colab) | E1–E3 | [ ] |
| Mission — exploration LunarLander-v3 + baseline documentée (≥ 50 épisodes) | M1 | [ ] |
| Mission — journal d'expériences TensorBoard + modèles sauvegardés | M2 | [ ] |
| Mission — agent > 200 de moyenne sur 100 épisodes (écart-type faible) → `models/best_model.zip` | M2 | [ ] |
| **Livrable 1** — Notebook mission complet et commenté (+ instructions API/GUI/dashboard) | M | [ ] |
| **Livrable 2** — Vidéo 20–30 s d'un atterrissage réussi (`.mp4`) | M3 | [ ] |
| **Livrable 3** — API FastAPI (`/play` : état → action) — code source | M3 | [ ] |
| **Livrable 4** — GUI Streamlit : partie jouée par l'agent (animation) — code source | M3 | [ ] |
| **Livrable 5** — Tableau de bord Streamlit : courbes, moyenne, écart-type, décisions | M3 | [ ] |
| Tests (API, chargement modèle, logique d'épisode) + lint ruff | M3 | [ ] |
| Zip `Titre_du_projet_nom_prenom` avec fichiers nommés `Nom_Prenom_n°_livrable_092026` | Bilan | [ ] |
| Fiche d'autoévaluation OpenClassrooms complétée | Bilan | [ ] |
| `README.md` final (résultats, reproduction, lancement API/GUI/dashboard) | Bilan | [ ] |

Légende : `[ ]` à faire · `[~]` en cours · `[x]` fait

## Vision d'ensemble

```
Étape 0 ──► R1/R2 ──► Exercice 1 ──► Exercice 2 ──► Exercice 3 ──► Mission 1 ──► Mission 2 ──► Mission 3 ──► Bilan
   │          │           │              │              │              │             │             │            │
 env uv    vidéos     CartPole       FrozenLake     CartPole       LunarLander   TensorBoard   API FastAPI   zip +
 Gymnasium  théorie   espaces +      Q-table        DQN manuel     exploration   hyperparams   GUI + dash    autoéval
 SB3 torch  + SB3     agent          Q-Learning     (PyTorch) +    + baseline    1 à la fois   + vidéo       + bilan
                      aléatoire      + évaluation   DQN SB3        (défaut)      → > 200       mp4           mentor
```

Progression pédagogique : **agent aléatoire → Q-table (tabulaire) → DQN (réseau de neurones) →
SB3 (bibliothèque) → agent optimisé et déployé**.

## Points de vigilance transverses (énoncé)

- **`Box` vs `Discrete`** : détermine l'algorithme (DQN = actions discrètes ; PPO = discret ou continu).
- **`env.step()` renvoie 5 valeurs** ; épisode terminé si `terminated` **ou** `truncated`.
- **Q-Learning** : `max` sur `new_state`, update sur `(state, action)`, decay epsilon, **pas d'apprentissage
  en évaluation**.
- **DQN** : distinguer `policy_net` / `target_net` ; `total_timesteps` ≠ nombre d'épisodes.
- **Score 200** = moyenne **stable** sur 100 épisodes, écart-type faible.
- **Un hyperparamètre à la fois** ; entraînement long → **planifier** et **sauvegarder**.
- **Logique RL côté API**, GUI = affichage seulement.
- **Ne pas versionner** modèles lourds / logs / vidéos (reconstructibles) ; livrables finaux copiés à part.

## Stack retenue (à justifier en soutenance)

| Brique | Choix |
|--------|-------|
| Environnements | Gymnasium (`box2d`, `classic-control`, `toy-text`) |
| Algorithmes | Stable-Baselines3 (DQN, PPO) + PyTorch CPU |
| From scratch | NumPy (Q-Learning), PyTorch (DQN manuel) |
| Suivi | TensorBoard |
| Tuning | manuel (énoncé) + Optuna (extra `tune`) |
| API | FastAPI + Uvicorn + Pydantic |
| GUI / Dashboard | Streamlit + Plotly |
| Vidéo | `RecordVideo` + moviepy |
| Env | uv, Python 3.11 |
