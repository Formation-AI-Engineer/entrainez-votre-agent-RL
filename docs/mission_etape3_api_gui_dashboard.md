# Mission — Étape 3 : Déployez une API, une interface graphique et un tableau de bord

## Objectif
Rendre le pilote automatique utilisable : une **API** pour interagir avec le modèle RL, une **interface
graphique** pour visualiser une partie jouée, et un **tableau de bord** interactif pour suivre les
performances. S'ajoute le livrable 2, la **vidéo** de 20 à 30 secondes.

## Prérequis (énoncé)
- Agent optimisé au-dessus de 200 de moyenne, et meilleur modèle sauvegardé.
  → fait : `models/best_model.zip` (PPO, 247,6 ± 27,1 sur 100 épisodes).

## Résultats attendus (énoncé)
- Une **API fonctionnelle** : un endpoint (ex. `/play`) acceptant un état et renvoyant une action.
- Un **GUI** affichant une partie jouée par l'agent.
- Un **tableau de bord** interactif montrant les métriques de performance sur les parties jouées.
- Code source et **instructions d'utilisation documentés dans le notebook**.

## Points de vigilance (énoncé)
- **Toute la logique RL côté API (backend), pas côté interface (frontend).**
- Générateurs ou lots plus petits en cas de saturation mémoire (les images d'une partie sont lourdes).

## Architecture retenue

```
lander/      logique RL : chargement du modèle, décision, déroulé d'une partie, journalisation
api/         FastAPI : expose lander/ par HTTP
app/         Streamlit : interface graphique + tableau de bord, n'appellent que l'API
scripts/     enregistrement de la vidéo
data/episodes/  une partie jouée = un fichier JSON (source du tableau de bord)
```

## Tâches

### M3.1 Module `lander/` — la logique RL
- [x] `config.py` : `ENV_ID`, `MODEL_PATH`, `EPISODES_LOG_DIR`, `API_URL` (lus dans l'environnement),
      libellés des actions et des observations, seuil de réussite
- [x] `agent.py` : `load_metadata`, `load_agent` (algorithme lu dans `best_model.json`, CPU),
      `action_scores` (probabilités PPO ou valeurs Q DQN), `predict` (action déterministe + détail)
- [x] `episode.py` : `play_episode` (déroulé complet, images optionnelles), `episode_outcome`
      (posé / crash / hors délai, lu sur la récompense du dernier pas), `save_episode`, `load_episodes`
- [x] Vérifié : partie jouée avec la graine 7 → **posé, 240,8 points, 358 pas, 55,8 de carburant** ;
      0,1 s sans images, 1,1 s avec les 359 images ; journal JSON de 62 Ko

### M3.2 API FastAPI — livrable 3
- [x] `api/schemas.py` : modèles Pydantic des requêtes et réponses (observation de 8 valeurs imposée)
- [x] `api/main.py` : modèle chargé **une seule fois** au démarrage (`lifespan`), erreur 503 si absent
- [x] `GET /health` : état de l'API et identité du modèle servi (PPO, 247,6)
- [x] `POST /play` : état → action, libellé et score des 4 actions ; 422 si l'observation est invalide
- [x] `POST /episode` : partie jouée côté serveur, déroulé complet, animation GIF optionnelle
      (154 Ko en base64), journalisation optionnelle
- [x] `GET /episodes` : parties journalisées et agrégats (moyenne, écart-type, taux de réussite, issues)
- [x] `GET /` redirige vers la documentation interactive `/docs`
- [x] Tests `tests/test_api.py` (8) et `tests/test_lander.py` (5) : **13 tests verts en 3 s**

### M3.3 Vidéo — livrable 2
- [x] `scripts/record_video.py` : joue des parties avec le modèle livré, ne retient que les
      réussites (≥ 200) et empile leurs images jusqu'à la durée minimale demandée (20 s par défaut),
      sans jamais couper une partie en vol ; une demi-seconde d'arrêt sur l'image finale
- [x] Vérifié : `videos/eagle1_landings.mp4` → **3 atterrissages (268,0 · 237,1 · 221,2),
      23,3 s à 50 images/s, 600 × 400, h264, 201 Ko**

### M3.4 Interface graphique — livrable 4
- [x] `app/gui.py` : barre latérale (adresse de l'API, état du modèle servi, graine, journalisation),
      `POST /episode` au clic, puis animation GIF, bilan (récompense / durée / carburant),
      télémétrie (récompense cumulée, altitude et vitesse verticale, moteurs utilisés) et déroulé détaillé
- [x] **Aucun import de Gymnasium ni de SB3** dans `app/` : seul `lander.config` est importé, pour
      l'adresse de l'API et les libellés des actions — il ne contient que des constantes
- [x] Vérifié avec `streamlit.testing.v1.AppTest` : page rendue sans exception, clic sur « Lancer une
      partie » → **posé, 240,8 points, 358 pas, GIF de 115 Ko, télémétrie de 358 × 10**

### M3.5 Tableau de bord — livrable 5
- [x] `app/dashboard.py` : indicateurs (parties, récompense moyenne ± écart-type, taux de réussite,
      carburant moyen), récompense de chaque partie face au seuil 200, part des **issues**
      (posé / crash / hors délai), **décisions de l'agent selon les circonstances** (altitude,
      vitesse verticale ou angle, au choix), et détail des parties en tableau
- [x] `GET /episodes/{id}` ajouté à l'API pour relire le déroulé pas à pas d'une partie journalisée
      (identifiant = nom du journal, validé par expression régulière côté `lander`)
- [x] Vérifié sur **37 parties journalisées** : **248,2 ± 32,0**, **97 % de réussite**, 36 posé /
      1 hors délai, 14 235 pas analysés. Lecture : moteur principal dans **100 %** des pas en chute
      rapide (9 pas), **59 %** entre 0,1 et 0,3 d'altitude, et **69 %** de « ne rien faire » au sol

### M3.6 Documentation
- [x] Partie 3 du notebook de mission : architecture et rôle de chaque dossier, tableau des endpoints,
      extrait du chargement du modèle au démarrage, validation Pydantic (422) et scores des actions.
      Pas d'appel à l'API dans le notebook : la démonstration se fait en direct (GUI + tableau de bord) ;
      la version avec appels via le client de test reste dans la branche `notebook-avec-api`
- [x] Section « instructions d'utilisation » : commandes des cinq livrables, solution si le port 8000 est
      occupé, et ce que montrent la GUI et le tableau de bord
- [x] `README.md` : commandes de lancement réelles (API, GUI, tableau de bord, vidéo, tests)
- [x] Seules les nouvelles cellules ont été exécutées : réexécuter le notebook entier relancerait les
      entraînements de l'étape 1 et changerait les chiffres déjà commentés

## Outils & ressources
- FastAPI, Streamlit, `RecordVideo` + moviepy.

## Statut : TERMINÉE (M3.1 à M3.6)
