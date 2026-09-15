# Problèmes, contraintes & questions pour le mentor

Journal des difficultés, contraintes et décisions rencontrées pendant le projet, à présenter en
session de mentorat. Classé par nature. Les **questions ouvertes** sont regroupées en fin de document.

---

## 1. Contraintes techniques (environnement local)

### 1.1 Box2D / swig pour LunarLander
- **Constat** : `gymnasium[box2d]` compile `box2d-py` depuis les sources et exige `swig` sur le `PATH` ;
  `swig` n'est pas présent sur la machine (WSL2, pas d'installation système).
- **Solution** : `uv tool install swig` (paquet PyPI fournissant le binaire) avant `uv sync`.
- **Impact** : documenté dans le README (étape d'installation supplémentaire pour reproduire).

### 1.2 CPU uniquement
- **Constat** : pas de GPU ; `torch` épinglé en variante CPU.
- **Impact** : entraînements LunarLander (10⁵–10⁶ pas) de plusieurs dizaines de minutes → expériences
  planifiées, lancées en arrière-plan, checkpoints. Colab reste une alternative pour libérer la machine.

### 1.3 Rendu headless (WSL2)
- `render_mode="rgb_array"` + `SDL_VIDEODRIVER=dummy` ; vidéo via `RecordVideo` + moviepy (ffmpeg embarqué).

## 2. Écarts par rapport à l'énoncé (à justifier)

### 2.1 Local + uv au lieu de Google Colab
- Projet structuré (packages `lander/`, `api/`, `app/`, tests, TensorBoard local) comme les projets
  précédents ; le notebook de mission reste le livrable 1 et peut être exporté vers Colab.

### 2.2 `LunarLander-v3` (Gymnasium ≥ 1.0)
- Beaucoup de tutoriels utilisent `LunarLander-v2` (Gym) : API `step` à 4 valeurs, `reset` sans `info`.
  On suit l'API Gymnasium 1.x (5 valeurs, `terminated`/`truncated`) conformément à l'énoncé.

### 2.3 Choix DQN vs PPO
- L'énoncé associe DQN au discret et PPO au continu. `LunarLander-v3` est discret → DQN, mais PPO
  fonctionne aussi en discret et est souvent plus stable. Décision : baseline des deux, optimisation de
  celui retenu (justifié par les résultats de l'étape 1). *À valider avec le mentor.*

### 2.4 Conventions de code
- **Identifiants en anglais** (fonctions, variables, constantes : `describe_space`, `initial_observation`,
  `ACTION_LABELS`…) ; **explications en français** (markdown, commentaires, docstrings, docs).
  Raison : standard du métier, cohérent avec les API manipulées (Gymnasium, SB3, PyTorch), code
  réutilisable tel quel dans les modules `lander/` / `api/`.
- **Graine unique `SEED = 42`** fixée partout (`env.reset(seed=…)`, `space.seed(…)`, plus tard `seed=` des
  modèles) → résultats reproductibles d'une exécution à l'autre.
- Notebooks **exécutés et versionnés avec leurs sorties** (le mentor les lit sans rien relancer) et
  vérifiés par `ruff check` / `ruff format`.

## 3. Décisions de réalisation (par activité)

### Exercice 1 — CartPole, politique aléatoire
- **Notebook autonome** (`notebooks/exercice1_cartpole_random.ipynb`) : n'importe rien de `lander/`, donc
  ouvrable tel quel dans Colab. Les exercices sont pédagogiques ; le package `lander/` est réservé à la mission.
- **Rendu headless** : `SDL_VIDEODRIVER=dummy` défini en tête de notebook (WSL2 sans écran) ;
  `render_mode="rgb_array"` + `matplotlib` au lieu de `"human"`.
- **Ajouts au-delà de l'énoncé** (tâche 1.1), pour préparer la suite :
  - comparaison `space.sample()` (valide mais irréaliste) vs `env.reset()` (état initial réaliste) ;
  - distinction **bornes de l'espace d'observation** (±4,8 m, ±24°) vs **conditions d'échec** (±2,4 m, ±12°) ;
  - tableau **CartPole / FrozenLake / LunarLander** : types d'espaces → Q-table / DQN / PPO applicables.
    Il justifie à l'avance l'enchaînement E2 (Q-table) → E3 (DQN) → mission (DQN et PPO).
- **Graine au premier `reset` seulement** (tâche 1.2) : `env.reset(seed=SEED)` à l'épisode 1, puis
  `env.reset()`. Re-seeder à chaque épisode rejouerait 10 fois **le même** état initial ; seeder une fois
  donne 10 épisodes différents mais reproductibles d'une exécution à l'autre.
- **Écart-type = `np.std`** (population, `ddof=0`), comme `evaluate_policy` de SB3 → chiffres comparables
  entre exercices et mission.
- **Boucle écrite en clair** telle que demandée par l'énoncé (vérification mentor), puis **factorisée**
  (`run_random_policy`) pour l'ajout suivant.
- **1 000 épisodes aléatoires** (< 1 s) → référence fiable **21,9 ± 11,2**. Nos 10 épisodes
  (26,4) la surestimaient de ~20 %, et la moyenne sur 10 épisodes varie de 14,2 à 34,6 selon le tirage.
  Démonstration chiffrée de la règle de la mission : évaluer sur ≥ 50–100 épisodes.
- **`truncated` montré par l'exemple** (tâche 1.3) : la politique aléatoire ne dépasse jamais ~100 pas,
  donc ne produit jamais `truncated`. J'ai ajouté une **heuristique écrite à la main**
  (`angle + vitesse angulaire > 0` → pousser à droite) qui tient les 500 pas. Elle rend la différence
  visible et montre que l'observation contient l'information nécessaire, ce que le DQN devra apprendre seul.
  Ce n'est **pas** un agent RL : la règle est codée, pas apprise. La partie 3 du notebook se limite à
  cette démonstration ; la théorie (épisode, `info`) est dans le cours de synthèse (`cours/02`).
- **`terminated` vs `truncated` relié au bootstrap** : si `terminated`, la cible vaut `r` ; si
  `truncated`, elle reste `r + γ max Q(s')`. Pour le DQN manuel (E3), le masque `(1 - dones)` sera construit
  à partir de `terminated` seulement — **à vérifier dans la boucle fournie par le mentor**.
- **Colab** : badge « Open in Colab » + cellule d'installation exécutée **uniquement sous Colab**
  (`swig` puis `gymnasium[classic-control,toy-text,box2d]`) ; ignorée en local. **Non testée sur Colab**
  (pas d'accès depuis la machine) ; le lien suppose le dépôt poussé et accessible (public, ou compte
  GitHub autorisé dans Colab). Solution de repli : partager le `.ipynb`, exécuté avec ses sorties.

## 4. Éléments à demander au mentor
- [ ] **Exercice 3, étape 2** : la **boucle d'entraînement DQN** (code fourni par le mentor selon l'énoncé).
- [ ] **Fiche d'autoévaluation** : confirmer où la télécharger (page « Mission »).
- [ ] Format du livrable API/GUI/dashboard : un `.py` unique par livrable ou un dossier de modules zippé ?

## 5. Questions ouvertes
- Budget d'entraînement raisonnable attendu pour dépasser 200 en CPU (≈ 5×10⁵ pas DQN ?) ;
- Écart-type « faible » : y a-t-il un seuil attendu (ex. < 50) ?
- Vidéo 20–30 s : un seul épisode ralenti ou plusieurs atterrissages enchaînés ?
- Le tableau de bord doit-il suivre les **parties jouées** (inférence) et/ou les **courbes d'entraînement** ?
  (Prévu : les deux.)

## Statut : journal vivant — à compléter à chaque difficulté rencontrée
