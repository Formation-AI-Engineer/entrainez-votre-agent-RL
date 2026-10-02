"""Interface graphique du pilote automatique Eagle-1 (livrable 4).

Cette page ne contient **aucune logique d'apprentissage** : elle demande une partie à l'API
(`POST /episode`), puis affiche l'animation renvoyée et la télémétrie du déroulé. Le seul import
du projet est `lander.config`, qui ne contient que des constantes (adresse de l'API, libellés) et
n'importe ni Gymnasium ni Stable-Baselines3.

Lancement (l'API doit tourner) :
    uv run streamlit run app/gui.py
    API_URL=http://127.0.0.1:8001 uv run streamlit run app/gui.py --server.port 8502
"""

from __future__ import annotations

import httpx
import pandas as pd
import streamlit as st

from lander.config import ACTION_LABELS, API_URL, SOLVED_THRESHOLD

EPISODE_TIMEOUT = 120.0  # une partie avec images prend ~2 s, large marge pour le GIF
OUTCOME_ICONS = {"posé": "✅", "crash": "💥", "hors délai": "⏳"}
# Noms d'affichage des 8 observations, dans l'ordre de `lander.config.OBSERVATION_LABELS`.
OBSERVATION_COLUMNS = [
    "position x",
    "altitude",
    "vitesse x",
    "vitesse verticale",
    "angle",
    "vitesse angulaire",
    "jambe gauche",
    "jambe droite",
]


def get_health(api_url: str) -> dict:
    """Interroge `GET /health` : l'API répond-elle, et quel modèle sert-elle ?"""
    response = httpx.get(f"{api_url}/health", timeout=10.0)
    response.raise_for_status()
    return response.json()


def post_episode(api_url: str, seed: int | None, save: bool) -> dict:
    """Demande une partie complète à l'API, avec son animation."""
    response = httpx.post(
        f"{api_url}/episode",
        json={"seed": seed, "render": True, "save": save},
        timeout=EPISODE_TIMEOUT,
    )
    response.raise_for_status()
    return response.json()


def show_animation(animation: str) -> None:
    """Affiche le GIF renvoyé par l'API (balise <img> : `st.image` n'anime pas les GIF)."""
    st.markdown(
        f'<img src="data:image/gif;base64,{animation}" style="width:100%;border-radius:8px">',
        unsafe_allow_html=True,
    )


def telemetry_frame(trajectory: list[dict]) -> pd.DataFrame:
    """Met le déroulé à plat : une ligne par pas, les 8 observations en colonnes."""
    frame = pd.DataFrame([step["observation"] for step in trajectory], columns=OBSERVATION_COLUMNS)
    frame["récompense cumulée"] = [step["total_reward"] for step in trajectory]
    frame["action"] = [ACTION_LABELS[step["action"]] for step in trajectory]
    frame.index.name = "pas"
    return frame


def main() -> None:
    """Construit la page : paramètres à gauche, partie jouée à droite."""
    st.set_page_config(page_title="Eagle-1 — pilote automatique", layout="wide")
    st.title("Eagle-1 — pilote automatique")
    st.caption("L'agent entraîné pose le module lunaire. Toute la décision est prise côté API.")

    with st.sidebar:
        st.header("Paramètres")
        api_url = st.text_input("Adresse de l'API", value=API_URL).rstrip("/")

        try:
            health = get_health(api_url)
            if health["model_loaded"]:
                st.success(
                    f"{health['algo']} · {health['mean_reward']} de moyenne · {health['env_id']}"
                )
            else:
                st.error(f"API en ligne mais sans modèle : {health['model_path']}")
        except httpx.HTTPError:
            st.error("API injoignable.")
            st.code("uv run uvicorn api.main:app --reload --port 8001", language="bash")
            st.stop()

        random_seed = st.checkbox(
            "Graine aléatoire", value=False, help="décocher pour rejouer à l'identique"
        )
        seed = None if random_seed else st.number_input("Graine", min_value=0, value=42, step=1)
        save = st.checkbox("Journaliser la partie", value=True, help="alimente le tableau de bord")
        if st.button("Lancer une partie", type="primary", width="stretch"):
            with st.spinner("Partie en cours côté API…"):
                st.session_state["episode"] = post_episode(api_url, seed, save)

    episode = st.session_state.get("episode")
    if episode is None:
        st.info("Choisissez une graine dans le panneau de gauche, puis lancez une partie.")
        st.stop()

    animation_column, telemetry_column = st.columns([1, 1])

    with animation_column:
        st.subheader(f"{OUTCOME_ICONS[episode['outcome']]} {episode['outcome'].capitalize()}")
        show_animation(episode["animation"])

    with telemetry_column:
        st.subheader("Bilan")
        reward_column, steps_column, fuel_column = st.columns(3)
        reward_column.metric(
            "Récompense totale",
            f"{episode['total_reward']:.1f}",
            delta=f"{episode['total_reward'] - SOLVED_THRESHOLD:+.1f} vs seuil 200",
        )
        steps_column.metric("Durée", f"{episode['steps']} pas")
        fuel_column.metric("Carburant", f"{episode['fuel_cost']:.1f}")

        telemetry = telemetry_frame(episode["trajectory"])
        st.caption("Récompense cumulée")
        st.line_chart(telemetry["récompense cumulée"], height=180)
        st.caption("Altitude et vitesse verticale")
        st.line_chart(telemetry[["altitude", "vitesse verticale"]], height=180)
        st.caption("Moteurs utilisés")
        st.bar_chart(telemetry["action"].value_counts(), height=180, horizontal=True)

    with st.expander("Déroulé détaillé (une ligne par pas)"):
        st.dataframe(telemetry, width="stretch")


if __name__ == "__main__":  # `streamlit run app/gui.py` exécute le module comme un script
    main()
