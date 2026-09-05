# Livrables et bilan

## Rappel (énoncé)
**Seuls les livrables de la mission sont évalués** et déposés sur la plateforme. Les exercices 1–3
produisent un notebook (ipynb / lien Colab) discuté avec le mentor.

| Activité | Livrable | Format |
|----------|----------|--------|
| Exercices 1–3 | Notebook | ipynb / lien Colab |
| Mission | 1. Notebook mission | ipynb / lien Colab |
| Mission | 2. Vidéo (20–30 s) | .mp4 / lien YouTube |
| Mission | 3. API | .py |
| Mission | 4. Interface graphique | .py |
| Mission | 5. Tableau de bord | .py / lien Looker Studio |

## Nommage et dépôt
Dossier zip **`Titre_du_projet_nom_prenom`** contenant chaque livrable nommé
**`Nom_Prenom_n°_nom_du_livrable_mmaaaa`** (mmaaaa = date de démarrage du projet → **092026**).

Exemple : `Camara_Lamine_1_Notebook_mission_092026.ipynb`.

### Tâches
- [ ] Créer `livrables/` (non versionné ou versionné sans artefacts lourds) avec :
  - [ ] `Camara_Lamine_1_Notebook_mission_092026.ipynb` (exécuté, sorties visibles, + lien Colab si utile)
  - [ ] `Camara_Lamine_2_Video_092026.mp4`
  - [ ] `Camara_Lamine_3_API_092026.py` (ou dossier `api/` + `lander/` zippé — vérifier la consigne « .py »
        avec le mentor : un fichier unique autonome est le plus sûr, générable depuis les modules)
  - [ ] `Camara_Lamine_4_GUI_092026.py`
  - [ ] `Camara_Lamine_5_Dashboard_092026.py`
  - [ ] `models/best_model.zip` + `requirements.txt` (`uv export --no-hashes`) pour que l'évaluateur puisse
        lancer les `.py`
- [ ] Zip `Entrainez_votre_agent_RL_Camara_Lamine.zip` ; vérifier taille (vidéo compressée) et ouverture
- [ ] Déposer sur la plateforme

## Fiche d'autoévaluation
- [ ] Télécharger la fiche d'autoévaluation depuis la page « Mission » ; la compléter (colonne « Notes »)
- [ ] La relire au regard des points de vigilance de chaque fiche (`docs/`)

## Session de bilan avec le mentor (dernière session)
1. [ ] Discuter la **fiche d'autoévaluation** et les commentaires laissés en « Notes »
2. [ ] Expliquer les **difficultés** rencontrées (cf. `points_mentor.md`) et ce qui a été le plus difficile
3. [ ] Présenter les **points forts**, ce qui a été apprécié et pourquoi ces tâches ont semblé plus faciles
4. [ ] Identifier les **actions à mener** : cours à revoir, éléments à approfondir, points de vigilance futurs

## Préparation (perso, `soutenance_prive/` non versionné)
- [ ] Script de présentation de la démo : GUI (1 atterrissage) → dashboard (KPI + décisions) → notebook
      (tableau des expériences)
- [ ] Questions probables : pourquoi DQN/PPO, rôle de gamma, replay buffer / target net, pourquoi 200,
      stabilité/écart-type, limites (sim → réel, robustesse au vent), logique backend vs frontend

## Statut : À FAIRE
