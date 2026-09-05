# 8. Déploiement : API, GUI, tableau de bord, vidéo

## 8.1 Architecture imposée : la logique RL côté backend
```
   GUI Streamlit ──HTTP──►  API FastAPI  ──►  lander/ (Gymnasium + modèle SB3)
   Dashboard     ──HTTP──►     │                 │
                               └── data/episodes/*.json ◄──── journal des parties
```
Règle de l'énoncé : **aucune logique RL dans le frontend**. La GUI n'importe ni `gymnasium` ni
`stable_baselines3` ; elle appelle l'API et affiche. Avantages : un seul endroit où le modèle est chargé,
GUI remplaçable (Streamlit, Gradio, web), testabilité (API testée avec un modèle mocké).

## 8.2 FastAPI : l'essentiel
```python
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

class PlayRequest(BaseModel):
    observation: list[float] = Field(..., min_length=8, max_length=8)
    @field_validator("observation")
    @classmethod
    def finite(cls, v):
        if not all(math.isfinite(x) for x in v): raise ValueError("valeurs non finies")
        return v

class PlayResponse(BaseModel):
    action: int
    action_name: str
    q_values: list[float] | None = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.agent = load_agent(settings.model_path, settings.model_algo)   # chargé UNE fois
    yield

app = FastAPI(title="Eagle-1 autopilot API", version="1.0.0", lifespan=lifespan)

@app.post("/play", response_model=PlayResponse)
def play(req: PlayRequest):
    agent = app.state.agent
    if agent is None: raise HTTPException(503, "modèle non chargé")
    action, q = agent.act(np.array(req.observation, dtype=np.float32))
    return PlayResponse(action=int(action), action_name=ACTION_NAMES[action], q_values=q)
```
- **Pydantic** valide les entrées → `422` automatique ; **Swagger** à `/docs`.
- `lifespan` + `app.state` : chargement unique (charger un `.zip` SB3 à chaque requête = lent).
- Endpoints prévus : `GET /health`, `POST /play` (état → action, exigé), `POST /episode` (joue une partie
  entière côté serveur, renvoie trajectoire + frames), `GET /episodes` (agrégats), `GET /model`.
- Codes : `422` entrée invalide, `503` modèle absent, `500` erreur interne (message générique, détail loggé).
- Lancer : `uv run uvicorn api.main:app --reload` ; tester : `curl -X POST localhost:8000/play -H
  "Content-Type: application/json" -d '{"observation":[0,1.4,0,0,0,0,0,0]}'`.
- Tests : `fastapi.testclient.TestClient` avec un agent factice injecté dans `app.state`.

## 8.3 Jouer une partie côté serveur
```python
def play_episode(agent, seed, render=True, frame_every=2):
    env = gym.make("LunarLander-v3", render_mode="rgb_array" if render else None)
    obs, _ = env.reset(seed=seed); frames, steps, total, fuel = [], [], 0.0, 0
    done = False
    while not done:
        action, q = agent.act(obs)
        obs, r, term, trunc, _ = env.step(action); total += r; fuel += (action == 2) * 0.3 + (action in (1, 3)) * 0.03
        steps.append(dict(obs=obs.tolist(), action=int(action), reward=float(r), q=q))
        if render and len(steps) % frame_every == 0: frames.append(env.render())
        done = term or trunc
    env.close()
    outcome = "landed" if total >= 200 else ("crashed" if term and total < 0 else "timeout/other")
    return dict(seed=seed, total_reward=total, n_steps=len(steps), outcome=outcome, fuel=fuel, steps=steps, frames=frames)
```
- **RAM** (point de vigilance de l'énoncé) : 1 000 frames 400×600×3 = 720 Mo. Sous-échantillonner
  (`frame_every`), réduire (`PIL.resize`), encoder en JPEG/PNG base64 ou produire un **GIF/MP4** côté
  serveur et renvoyer le fichier ; ou streamer par lots (générateur).
- Journaliser chaque partie en JSON (`data/episodes/`) sans les frames : c'est la **source du dashboard**.

## 8.4 Streamlit : GUI
```python
import streamlit as st, httpx
st.title("Eagle-1 — pilote automatique")
seed = st.number_input("Seed", 0, 10_000, 42)
if st.button("Lancer l'atterrissage"):
    with st.spinner("L'agent pilote…"):
        ep = httpx.post(f"{API_URL}/episode", json={"seed": seed, "render": True}, timeout=120).json()
    placeholder = st.empty()
    for i, frame_b64 in enumerate(ep["frames"]):
        placeholder.image(base64.b64decode(frame_b64), caption=f"pas {i*2} · action {ep['steps'][i*2]['action']}")
        time.sleep(0.03)
    st.metric("Récompense totale", f"{ep['total_reward']:.1f}"); st.write(ep["outcome"])
```
- `st.empty()` + boucle = animation simple ; alternative : afficher un GIF (`st.image(gif_bytes)`).
- Montrer la télémétrie (altitude, vitesses, angle) et l'action courante à côté de l'image.
- Mode dégradé si l'API ne répond pas (`try/except httpx.ConnectError`).

## 8.5 Streamlit + Plotly : tableau de bord
Contenu attendu (énoncé) : courbes de récompense, moyenne, écart-type, **décisions de l'IA selon les
circonstances**.
- KPI (`st.metric`) : nb de parties, moyenne, σ, % atterrissages (≥ 200), % crashs, carburant moyen.
- Récompense par partie + moyenne glissante ; histogramme/boxplot ; récompense cumulée dans une partie.
- **Décisions** : croiser l'action avec la situation : altitude (haute / approche / contact), vitesse
  verticale, angle → barres empilées ou heatmap « % d'usage du moteur principal par tranche d'altitude ».
  Les Q-values renvoyées par l'API montrent la « confiance » de l'agent.
- Courbes d'entraînement : lire les fichiers TensorBoard
  (`tensorboard.backend.event_processing.event_accumulator.EventAccumulator`) ou un CSV exporté.
- Données : `GET /episodes` ou lecture directe de `data/episodes/*.json` (`pandas.json_normalize`).
- Looker Studio est une alternative sans code (connecter un Google Sheet exporté) ; Streamlit reste
  cohérent avec le reste et se lance en local.

## 8.6 Vidéo du livrable 2
```python
env = gym.make("LunarLander-v3", render_mode="rgb_array")
env = RecordVideo(env, "videos/", episode_trigger=lambda e: True, name_prefix="eagle1")
```
- Jouer avec le meilleur modèle (déterministe) sur plusieurs seeds, ne garder que les épisodes ≥ 200.
- Un épisode dure 4–8 s à 50 fps → concaténer 3–5 atterrissages (moviepy `concatenate_videoclips`) ou
  ralentir (`fps=25`) pour tenir **20–30 s** ; ajouter un texte (score, seed) avec `TextClip` si simple.
- Headless : `SDL_VIDEODRIVER=dummy` ; ffmpeg fourni par `imageio-ffmpeg`.

## 8.7 Qualité et livraison
- Tests : chargement du modèle, `/play` valide/invalide, `/episode` sur un agent factice, `play_episode`
  sur un agent aléatoire (rapide).
- `ruff check .`, `pytest` ; README avec les commandes ; notebook section « Déploiement » avec les
  instructions et des extraits de code (exigé par l'énoncé).
- Bonus : Dockerfile (API) + docker-compose (API + UI), comme au projet 7.
