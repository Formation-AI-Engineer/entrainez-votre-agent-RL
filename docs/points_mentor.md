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
- **Notebook autonome** (`notebooks/exercice1_cartpole_random.ipynb`) : n'importe rien de `lander/`.
  Les exercices sont pédagogiques ; le package `lander/` est réservé à la mission.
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
- **Une seule fonction `run_policy(env, policy, ...)`**, la politique en paramètre, pour la boucle de
  l'énoncé (10 épisodes aléatoires, `verbose=True` → affichage par épisode), pour les 1 000 épisodes et
  pour la démonstration `terminated`/`truncated` : aucune duplication de la boucle. Le `for` et le `while`
  interne demandés par l'énoncé sont dans la fonction. `env` sert jusqu'à la fin et `env.close()` est la
  dernière cellule du notebook.
- **1 000 épisodes aléatoires** (< 1 s) → référence fiable **21,9 ± 11,2**. Nos 10 épisodes
  (26,4) la surestimaient de ~20 %, et la moyenne sur 10 épisodes varie de 14,2 à 34,6 selon le tirage.
  Démonstration chiffrée de la règle de la mission : évaluer sur ≥ 50–100 épisodes.
- **Pas de bilan séparé des 10 épisodes ni de graphiques** (diagramme en barres et histogrammes supprimés) :
  l'étude sur 1 000 épisodes se limite à la moyenne ± écart-type (10 et 1 000 épisodes) et à l'écart
  des moyennes sur 10 épisodes (14,2 à 34,6).
- **`truncated` montré par l'exemple** (tâche 1.3) : la politique aléatoire ne dépasse jamais ~100 pas,
  donc ne produit jamais `truncated`. J'ai ajouté une **heuristique écrite à la main**
  (`angle + vitesse angulaire > 0` → pousser à droite) qui tient les 500 pas. Elle rend la différence
  visible et montre que l'observation contient l'information nécessaire, ce que le DQN devra apprendre seul.
  Ce n'est **pas** un agent RL : la règle est codée, pas apprise. La partie 3 du notebook se limite à
  cette démonstration ; la théorie (épisode, `info`) est dans le cours de synthèse (`cours/02`).
- **`terminated` vs `truncated` relié au bootstrap** : si `terminated`, la cible vaut `r` ; si
  `truncated`, elle reste `r + γ max Q(s')`. Pour le DQN manuel (E3), le masque `(1 - dones)` sera construit
  à partir de `terminated` seulement — **à vérifier dans la boucle fournie par le mentor**.
- **Pas de cellule d'installation Colab** : non demandée par l'énoncé (les librairies sont un prérequis,
  couvert par l'étape 0 avec `uv`). Partage au mentor par le fichier `.ipynb` exécuté, sorties visibles.

### Exercice 2 — FrozenLake, Q-Learning
- **Périmètre** : les trois étapes de l'énoncé (Q-table, boucle de Q-Learning, évaluation). L'étape
  « Restitution » de la fiche initiale, absente de l'énoncé, est retirée.
- **Ajouts retenus**, courts et utiles à la compréhension : carte du lac avec les numéros d'état ;
  progression affichée pendant l'entraînement (pas de graphique) ; Q-table finale et politique apprise en
  flèches ; comparaison avec un agent aléatoire. **Écarté** : la comparaison avec le lac non glissant, qui
  demanderait un second entraînement complet.
- **`is_slippery=True` écrit explicitement** dans `gym.make`, alors que c'est la valeur par défaut : la
  glace glissante change tout (environ 1 action sur 3 exécutée comme demandé), autant la rendre visible.

- **Hyperparamètres choisis après un petit balayage** (16 combinaisons, évaluation sur 100 et 1 000
  épisodes) : α ∈ {0,1 ; 0,05}, γ ∈ {0,99 ; 0,95}, 10 000 ou 20 000 épisodes, décroissance 0,999 ou
  0,9995. Avec γ = 0,99, toutes les combinaisons donnent 72–73 % sur 1 000 épisodes ; γ = 0,95 est
  instable (jusqu'à 23 %). Retenu : α = 0,1, γ = 0,99, 10 000 épisodes, décroissance 0,999 (≈ 4 s).
- **Politique apprise vérifiée** : identique à la politique optimale calculée par itération sur les
  valeurs à partir du modèle de l'environnement (`env.unwrapped.P`) ; réussite théorique 74,0 % en
  100 pas au plus (82,4 % sans limite de pas).
- **Générateur séparé pour epsilon-greedy** : `np.random.default_rng(SEED)` pour le tirage « explorer ou
  exploiter » (API NumPy recommandée) et `env.action_space.seed(SEED)` pour les actions explorées →
  entraînement reproductible.

- **Une seule fonction `evaluate_agent(env, policy, n_episodes, seed)`** pour l'agent entraîné et pour
  l'agent aléatoire : la boucle d'évaluation demandée par l'énoncé est dans la fonction, la politique est
  un paramètre (même choix qu'à l'exercice 1).
- **Résultat** : 69 % sur 100 épisodes (3 % pour le hasard), pour un maximum théorique de 74 %. Une mesure
  sur 100 épisodes varie d'environ ± 4 points : l'écart 69 %/74 % n'est pas significatif.

### Exercice 3 — CartPole, DQN
- **Périmètre** : les trois étapes de l'énoncé. L'étape 2 dépend du **code de la boucle d'entraînement
  fourni par le mentor** (l'énoncé le dit explicitement) : la tâche 3.2 reste en attente.
- **Réseau retenu** : 3 couches `Linear` 4 → 128 → 128 → 2, activations `F.relu` (17 410 paramètres).
- **Ajouts retenus**, courts : un `forward` sur une observation réelle (montre la forme (1, 4) attendue par
  PyTorch et les 2 valeurs Q en sortie) et une démonstration du replay buffer (5 transitions dans une
  mémoire de capacité 3, pour voir l'oubli automatique et le tirage au hasard).

- **Alias `SB3DQN`** : `from stable_baselines3 import DQN` écraserait la classe `DQN` écrite à la main à
  l'étape 1 ; l'alias permet de garder les deux et de les distinguer, comme le demande l'énoncé.
- **Chemins relatifs depuis `notebooks/`** : `tensorboard_log="../logs/"` et modèle sauvegardé dans
  `../models/dqn_cartpole.zip` (les deux dossiers ne sont pas versionnés). `log_interval=50` évite des
  centaines de tableaux dans le notebook.
- **Résultat DQN SB3 par défaut : 22,7 ± 4,0 sur 100 épisodes** (max 500), à peine mieux qu'une politique
  aléatoire (≈ 22). Les valeurs par défaut de SB3 (lr 1e-4, `target_update_interval=10000`) sont prévues
  pour des entraînements bien plus longs. L'énoncé n'impose pas de score (≥ 5 000 pas, 25 000 mieux).
  **Décision** : on garde ce résultat **et** on ajoute un second entraînement à budget égal avec les
  hyperparamètres CartPole de *RL Baselines3 Zoo* → **198,4 ± 22,1** contre 22,7 ± 4,0. Le changement
  décisif est `target_update_interval` (10 au lieu de 10 000), devant le taux d'apprentissage et le
  rythme `train_freq` / `gradient_steps`.

- **Graine de l'environnement d'évaluation** : `evaluate_policy` ne seede pas les épisodes ; sans
  `eval_env.reset(seed=SEED)`, la moyenne bougeait de plusieurs points d'une exécution à l'autre
  (23,2 puis 21,9 pour le même modèle). L'entraînement, lui, est reproductible (mêmes courbes à chaque
  exécution).

- **Courbes d'entraînement dans le notebook** : `logs/` n'étant pas versionné, les courbes TensorBoard
  seraient invisibles pour le mentor. Elles sont donc relues avec `EventAccumulator` et tracées dans le
  notebook. Les runs sont nommés (`tb_log_name="DQN_defaut"` / `"DQN_regle"`) au lieu de `DQN_1`, `DQN_2`.
  Lecture : la courbe réglée monte jusqu'à ~134 puis chute à ~60 (instabilité classique du DQN) et termine
  à 76, alors que l'évaluation de la politique finale donne 198,4 — `ep_rew_mean` inclut l'exploration et
  les anciennes versions de la politique.

### Mission — étape 1 (LunarLander-v3)
- **Périmètre** : les tâches de l'énoncé (explorer les espaces, choisir l'algorithme selon l'espace
  d'action, entraîner un premier agent par défaut et l'évaluer sur ≥ 50 épisodes).
- **Ajout retenu** : une politique aléatoire évaluée sur 50 épisodes (**−172,0 ± 111,0**) comme référence
  basse, et le rendu d'un état initial. Les deux tiennent en une cellule chacun.
- **DQN et PPO testés tous les deux** en base de référence : l'énoncé impose DQN pour le discret, mais PPO
  accepte aussi le discret. Le choix pour l'étape 2 sera justifié par les chiffres mesurés.
- **Vitesse mesurée sur la machine** : DQN ≈ 1,2 min pour 100 000 pas, PPO ≈ 2,3 min — les entraînements
  de la mission restent confortables en CPU.

- **Bases de référence (100 000 pas, 50 épisodes d'évaluation)** : DQN **15,5 ± 135,3**, PPO
  **−16,9 ± 136,4**, contre −172,0 ± 111,0 pour le hasard. DQN devance PPO à budget égal, mais l'écart
  (32 points) est petit devant l'écart-type : les deux algorithmes restent candidats pour l'étape 2.
- **Étape 2 lancée via `scripts/tune.py`** plutôt que dans le notebook : la campagne dure environ une
  heure. Le script écrit `eval/experiments.csv` et les journaux TensorBoard ; le notebook relira les
  résultats, ce qui garde sa réexécution rapide.

- **Boucle d'entraînement DQN reçue du mentor** (23/09/2026) et intégrée avec nos classes de la tâche
  3.1 : son `ReplayBuffer` et son `DQN` en double sont écartés, notre buffer étant compatible avec son
  `optimize_model` (`zip(*transitions)`). Résultat : moyenne des 50 derniers épisodes de 11 à **133** en
  600 épisodes (2 min).
- **Deux corrections apportées à son code, à lui signaler** :
  - il coupait la valeur future sur `terminated or truncated` ; une coupure à 500 pas n'est pas une fin
    du problème, donc on ne coupe que sur `terminated` (c'est aussi ce que fait le tutoriel DQN officiel
    de PyTorch, cité en ressource par l'énoncé) ;
  - aucune graine n'était fixée : ajout de `env.reset(seed=…)` et `action_space.seed(…)`.

### Mission — étape 2 (optimisation)
- **Campagne de 10 expériences (1 h 20)** via `scripts/tune.py`, un hyperparamètre à la fois à partir des
  valeurs par défaut de DQN, puis deux combinaisons évaluées sur 100 épisodes.
- **Constat marquant** : pris isolément, la plupart des changements **dégradent** le résultat
  (`learning_rate` seul : −134,5 contre 15,5 pour la référence). Seule leur **combinaison**, avec un
  budget plus large, fait la différence.
- **PPO retenu plutôt que DQN** : 247,6 ± 27,1 (98 % des épisodes ≥ 200) contre 192,1 ± 108,1 pour le DQN
  combiné. La règle de l'énoncé (DQN pour le discret) reste valable, mais la mesure tranche, surtout sur
  la **régularité** exigée par l'énoncé. La courbe du DQN combiné monte à 180 puis s'effondre vers 40 :
  instabilité classique, déjà observée sur CartPole. **À discuter en session de mentorat.**
- **Piste non explorée, faute de temps** : un `EvalCallback` qui sauvegarde le meilleur modèle en cours
  d'entraînement aurait rattrapé le pic du DQN combiné.
- **Modèle final** : `models/best_model.zip` + `best_model.json` (algorithme, budget, score, date).
  Évaluation finale après rechargement : **247,6 ± 27,1**, aucun épisode négatif.

### Mission — étape 3 (déploiement)
- **Séparation stricte demandée par l'énoncé** : toute la logique RL est dans `lander/` (chargement du
  modèle, décision, déroulé d'une partie, journalisation). L'API expose ce module ; les interfaces
  Streamlit n'appellent que l'API et n'importent ni Gymnasium ni SB3.
- **Issue d'une partie lue sur la récompense du dernier pas** (+100 posé, −100 crash, sinon hors délai) :
  la récompense totale ne suffit pas à distinguer une pose d'un crash, comme l'ont montré les mesures de
  l'étape 1.
- **Scores par action enregistrés à chaque pas** (probabilités pour PPO, valeurs Q pour DQN) : c'est la
  matière première de la partie « décisions de l'IA selon les circonstances » du tableau de bord.
- **Images optionnelles** (`record_frames`) : une partie coûte 0,1 s sans images et 1,1 s avec, et les 359
  images ne sont jamais écrites sur disque. Le journal JSON d'une partie pèse 62 Ko.
- **Vidéo (livrable 2) : plusieurs atterrissages enchaînés** plutôt qu'un seul épisode ralenti. Une
  partie réussie dure environ 7 s à 50 images/s ; trois parties donnent 23,3 s, dans la fenêtre des
  20 à 30 s. `scripts/record_video.py` rejoue les graines 0, 1, 2… avec le modèle livré, **n'empile
  que les parties réussies** (≥ 200) et s'arrête dès que la durée minimale est atteinte, sans jamais
  couper une partie en vol — d'où une durée légèrement variable plutôt qu'un montage tronqué.
- **`RecordVideo` de Gymnasium écarté** : le wrapper enregistre un fichier par épisode, réussi ou non.
  Les images sont déjà produites par `play_episode(record_frames=True)`, il suffit de les concaténer
  et de les écrire une fois en h264 (imageio-ffmpeg).
- **GUI : un seul appel `POST /episode`** plutôt qu'un appel `POST /play` par pas de temps. La partie
  est jouée côté serveur, l'interface reçoit le déroulé complet et l'animation en une réponse : c'est
  la séparation demandée (aucune boucle d'environnement côté interface) et une seule requête HTTP.
- **Interface testée sans navigateur** avec `streamlit.testing.v1.AppTest` : le script est exécuté,
  le clic sur le bouton simulé, et on vérifie qu'aucune exception n'est levée et que les valeurs
  affichées sont les bonnes. D'où le code de la page rangé dans une fonction `main()` appelée sous
  `if __name__ == "__main__"` : importable pour les tests, exécutable par `streamlit run`.
- **Animation affichée via une balise `<img>`** et non `st.image` : `st.image` ne rejoue pas les GIF animés.
- **Tableau de bord alimenté par l'API, pas par les fichiers** : `GET /episodes` pour les agrégats et
  `GET /episodes/{id}` pour le déroulé d'une partie. Le second endpoint a été ajouté pour la partie
  « décisions selon les circonstances », qui a besoin du pas à pas. L'identifiant est le nom du journal,
  validé par expression régulière dans `lander.episode.load_episode` : l'API ne peut pas être amenée à
  lire un fichier arbitraire (deux tests le vérifient).
- **Décisions selon les circonstances** : les pas de toutes les parties sont rangés en tranches
  (altitude, vitesse verticale ou angle — la circonstance est un paramètre, une seule fonction trace
  le graphique) et on affiche la part de chaque moteur dans chaque tranche. Le nombre de pas de la
  tranche apparaît au survol, car certaines tranches sont très peu peuplées (9 pas en chute rapide
  sur 14 235) et une part de 100 % y serait trompeuse.
- **Couleurs choisies puis validées** (contraste, bandes de luminosité, séparation pour les daltonismes
  protan / deutan / tritan) pour les deux thèmes de Streamlit, clair et sombre. Vert et rouge étant
  proches à l'œil daltonien, l'issue d'une partie est toujours accompagnée de son icône et de son nom :
  la couleur ne porte jamais seule l'information. Les parts empilées sont étiquetées directement.
- **Graine par défaut de la GUI : 42**, comme `SEED` partout ailleurs. Dans la GUI, la graine ne sert
  qu'à choisir la partie rejouée (terrain et poussée initiale) ; 42 donne un atterrissage réussi.
- **Partie 3 du notebook sans appel à l'API** : l'énoncé demande d'y documenter le code et les
  instructions d'utilisation, pas d'interroger l'API. Les appels via le client de test de FastAPI
  doublaient le tableau de bord, figeaient des chiffres qui changent à chaque partie jouée
  (`data/episodes/`) et liaient le notebook à `api/`. La démonstration se fait en direct (GUI +
  tableau de bord) ; l'ancienne version reste dans la branche `notebook-avec-api`.

## 4. Éléments à demander au mentor
- [ ] **Fiche d'autoévaluation** : confirmer où la télécharger (page « Mission »).
- [ ] Format du livrable API/GUI/dashboard : un `.py` unique par livrable ou un dossier de modules zippé ?

## 5. Questions ouvertes
- Budget d'entraînement raisonnable attendu pour dépasser 200 en CPU (≈ 5×10⁵ pas DQN ?) ;
- Écart-type « faible » : y a-t-il un seuil attendu (ex. < 50) ?
- Vidéo 20–30 s : plusieurs atterrissages enchaînés retenus ; confirmer que c'est bien attendu.
- Le tableau de bord doit-il suivre les **parties jouées** (inférence) et/ou les **courbes d'entraînement** ?
  (Prévu : les deux.)

## Statut : journal vivant — à compléter à chaque difficulté rencontrée
