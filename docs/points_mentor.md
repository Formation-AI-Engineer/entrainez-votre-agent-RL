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

## 3. Éléments à demander au mentor
- [ ] **Exercice 3, étape 2** : la **boucle d'entraînement DQN** (code fourni par le mentor selon l'énoncé).
- [ ] **Fiche d'autoévaluation** : confirmer où la télécharger (page « Mission »).
- [ ] Format du livrable API/GUI/dashboard : un `.py` unique par livrable ou un dossier de modules zippé ?

## 4. Questions ouvertes
- Budget d'entraînement raisonnable attendu pour dépasser 200 en CPU (≈ 5×10⁵ pas DQN ?) ;
- Écart-type « faible » : y a-t-il un seuil attendu (ex. < 50) ?
- Vidéo 20–30 s : un seul épisode ralenti ou plusieurs atterrissages enchaînés ?
- Le tableau de bord doit-il suivre les **parties jouées** (inférence) et/ou les **courbes d'entraînement** ?
  (Prévu : les deux.)

## Statut : journal vivant — à compléter à chaque difficulté rencontrée
