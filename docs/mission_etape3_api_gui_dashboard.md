# Mission — Étape 3 : Déployez une API, une interface graphique et un tableau de bord

## Objectif
Rendre le pilote automatique utilisable : une **API** pour interagir avec le modèle RL, une **GUI** pour
visualiser une partie jouée par l'agent, un **tableau de bord** interactif de suivi des performances.
Produire aussi la **vidéo** (livrable 2) d'un atterrissage réussi.

## Prérequis (énoncé)
- Agent optimisé avec récompense moyenne **> 200** ; **meilleur modèle sauvegardé** (`models/best_model.zip`).

## Résultats attendus (énoncé)
- Une **API fonctionnelle** (FastAPI/Flask) : endpoint **`/play`** acceptant un **état** et renvoyant une **action**.
- Un **GUI** (Streamlit/Gradio) affichant une **partie jouée** par l'agent (animation de l'atterrissage).
- Un **tableau de bord** (Streamlit/Gradio/Looker Studio) : courbes de récompense, **moyenne**, **écart-type**,
  **décisions prises par l'IA selon le type de circonstance**, etc.
- Code source et **instructions d'utilisation documentés dans le notebook**.

## Tâches

### M3.1 Logique métier RL (backend, package `lander/`)
- [ ] `lander/config.py` : chargement `.env.local` / `.env` (`MODEL_PATH`, `MODEL_ALGO`, `ENV_ID`, `EPISODES_LOG_DIR`)
- [ ] `lander/agent.py` : `load_agent(path, algo)` (DQN/PPO SB3, CPU) ; `predict(obs) -> action` déterministe ;
      exposer les Q-values / probabilités d'action (utile au dashboard « décisions »)
- [ ] `lander/episode.py` : `play_episode(agent, seed, record_frames=True)` → frames `rgb_array`, trajectoire
      (obs, action, reward, cumul), résultat (atterri / crash / timeout), carburant consommé (compteur moteur)
- [ ] `lander/logging.py` : journaliser chaque partie en `data/episodes/{timestamp}_{seed}.json` (métriques +
      trajectoire) → source du tableau de bord
- [ ] Tests `tests/test_agent.py`, `tests/test_episode.py` (modèle mocké ou petit modèle entraîné 1 000 pas en fixture)

### M3.2 API REST (FastAPI) — livrable 3
- [ ] `api/main.py` : app FastAPI (titre, description, version) ; **chargement du modèle une seule fois** au
      démarrage (`lifespan`, `app.state`) ; `api/schemas.py` (Pydantic)
- [ ] `GET /health` → statut, algo, chemin modèle, env ; `GET /` → redirection Swagger `/docs`
- [ ] `POST /play` : corps `{ "observation": [8 floats] }` → `{ "action": int, "action_name": str,
      "q_values"|"probs": [...] }` ; validation (8 valeurs, finies) → `422`
- [ ] `POST /episode` : `{ "seed": int, "render": bool }` → joue une partie complète **côté serveur**
      (`play_episode`) → récompense totale, nb de pas, résultat, trajectoire, frames encodées (PNG base64 ou
      GIF/MP4) ; journalise la partie (`data/episodes/`)
- [ ] `GET /episodes` → liste/agrégats des parties jouées (alimente le dashboard) ; `GET /model` → métadonnées
      + hyperparamètres du modèle servi
- [ ] Erreurs : modèle absent → `503` ; erreur interne → `500` message générique (détail loggé)
- [ ] Tests `tests/test_api.py` (`TestClient`, modèle mocké) : `/health`, `/play` valide, `/play` invalide
      `422`, `/episode`
- [ ] Documenter les routes (docstrings → Swagger) ; exemple `curl` dans le README et le notebook

### M3.3 Interface graphique (Streamlit) — livrable 4
- [ ] `app/gui.py` : paramètres (seed, vitesse), bouton « Lancer l'atterrissage » → appel `POST /episode`
      (via `httpx`, `API_URL`), **animation** des frames (`st.image` en boucle ou GIF généré), affichage en
      temps réel : pas, action courante (nom + icône), récompense cumulée, télémétrie (altitude, vitesses, angle)
- [ ] Panneau résultat : atterri / crash, récompense totale, carburant, durée ; comparaison avec un agent
      aléatoire (option)
- [ ] **Aucune logique RL dans la GUI** (pas d'import SB3 / gymnasium côté `app/`) — tout passe par l'API
- [ ] Mode dégradé si l'API est injoignable (message clair)

### M3.4 Tableau de bord (Streamlit + Plotly) — livrable 5
- [ ] `app/dashboard.py` : source = `GET /episodes` (ou lecture `data/episodes/*.json` en fallback)
- [ ] KPI : nombre de parties, **récompense moyenne**, **écart-type**, taux d'atterrissage réussi (≥ 200),
      taux de crash, carburant moyen, durée moyenne
- [ ] Graphiques : récompense par partie (+ moyenne glissante), histogramme / boxplot des récompenses,
      courbe de récompense cumulée au sein d'une partie sélectionnée
- [ ] **Décisions de l'IA selon les circonstances** : distribution des actions par phase (altitude haute /
      approche / contact), par vitesse verticale, par angle ; heatmap action × situation ; fréquence d'usage
      du moteur principal (carburant)
- [ ] Courbes d'entraînement : lecture des logs TensorBoard (`tensorboard.backend.event_processing` ou export
      CSV) → `ep_rew_mean` par run, comparaison des expériences de l'étape 2
- [ ] Filtres : seed, période, résultat ; bouton « Jouer N parties » (appelle l'API) pour enrichir le suivi
- [ ] Script `scripts/play_episodes.py --n 100` pour pré-remplir `data/episodes/`

### M3.5 Vidéo — livrable 2
- [ ] `scripts/record_video.py --model models/best_model.zip --seed S` : `gym.make(..., render_mode="rgb_array")`
      + `gymnasium.wrappers.RecordVideo` (moviepy) ; ne garder qu'un épisode **réussi** (récompense ≥ 200)
- [ ] Durée **20–30 s** : à 50 fps un épisode LunarLander fait 200–400 pas (4–8 s) → assembler 3–5
      atterrissages réussis ou ralentir (fps 25) ; ajouter un bandeau texte (score, pas) si simple
- [ ] Export `videos/eagle1_landing.mp4` (H.264) ; vérifier lecture ; copier vers les livrables

### M3.6 Documentation & qualité
- [ ] Notebook — section « 6. Déploiement » : architecture, code source clé (extraits), **instructions
      d'utilisation** (installation, lancement API / GUI / dashboard, exemples d'appel)
- [ ] README : commandes de lancement ; `ruff check .` + `pytest` verts
- [ ] Bonus : `Dockerfile` / `docker-compose` (API + UI) comme au projet 7

## Points de vigilance (énoncé)
- **Toute la logique RL côté API (backend), pas côté GUI (frontend).**
- **Générateurs / batchs plus petits** en cas de saturation RAM (frames : ne pas garder 1 000 images 600×400
  en mémoire côté client → réduire la résolution, sous-échantillonner, streamer par lots ou générer un GIF/MP4
  côté serveur).
- **Documenter** le code source et les instructions dans le notebook.
- (Local) Rendu headless : `SDL_VIDEODRIVER=dummy` côté API ; **charger le modèle une seule fois** ;
  `/episode` peut prendre quelques secondes → prévoir un spinner côté GUI.

## Outils & ressources
- FastAPI (tutorial), Streamlit (docs), Gradio (quickstart), Looker Studio, Plotly, `RecordVideo`, moviepy.

## Statut : À FAIRE
