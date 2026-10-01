"""Tableau de bord des parties jouées par le pilote automatique Eagle-1 (livrable 5).

Source unique : l'API. `GET /episodes` donne les agrégats et le résumé de chaque partie,
`GET /episodes/{id}` le déroulé pas à pas d'une partie (pour analyser les décisions de l'agent).
Comme la GUI, cette page n'importe ni Gymnasium ni Stable-Baselines3.

Lancement (l'API doit tourner) :
    uv run streamlit run app/dashboard.py
    API_URL=http://127.0.0.1:8001 uv run streamlit run app/dashboard.py --server.port 8503
"""

from __future__ import annotations

import httpx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from lander.config import ACTION_LABELS, API_URL, SOLVED_THRESHOLD

ACTION_ORDER = [ACTION_LABELS[action] for action in sorted(ACTION_LABELS)]
OUTCOME_ICONS = {"posé": "✅", "crash": "💥", "hors délai": "⏳"}

# Couleurs validées pour les deux fonds de Streamlit (clair #ffffff, sombre #0e1117) : quatre
# teintes catégorielles pour les actions, et les couleurs d'état pour les issues. Vert et rouge
# étant proches pour un œil daltonien, l'issue est toujours accompagnée de son icône et de son nom.
PALETTES = {
    "light": {
        "surface": "#ffffff",
        "ink": "#0b0b0b",
        "muted": "#898781",
        "grid": "#e1e0d9",
        "actions": ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"],
        "outcomes": {"posé": "#0ca30c", "crash": "#d03b3b", "hors délai": "#fab219"},
    },
    "dark": {
        "surface": "#0e1117",
        "ink": "#ffffff",
        "muted": "#898781",
        "grid": "#2c2c2a",
        "actions": ["#3987e5", "#d95926", "#199e70", "#c98500"],
        "outcomes": {"posé": "#0ca30c", "crash": "#d03b3b", "hors délai": "#fab219"},
    },
}

# Circonstance → valeur observée, tranches et libellés. Une seule fonction trace le graphique,
# la circonstance est un paramètre.
CIRCUMSTANCES = {
    "altitude": (
        1,
        [-0.1, 0.1, 0.3, 0.6, 2.0],
        ["< 0,1 (au sol)", "0,1 – 0,3", "0,3 – 0,6", "> 0,6"],
    ),
    "vitesse verticale": (
        3,
        [-3.0, -0.5, -0.2, 0.0, 3.0],
        ["< −0,5 (chute rapide)", "−0,5 – −0,2", "−0,2 – 0", "> 0 (remontée)"],
    ),
    "angle": (4, [-1.5, -0.1, 0.1, 1.5], ["< −0,1", "−0,1 – 0,1", "> 0,1"]),
}


def tokens() -> dict:
    """Jeu de couleurs correspondant au thème Streamlit actif (clair ou sombre)."""
    theme = getattr(getattr(st, "context", None), "theme", None)
    return PALETTES.get(getattr(theme, "type", "light") or "light", PALETTES["light"])


@st.cache_data(ttl=30, show_spinner=False)
def get_episodes(api_url: str) -> dict:
    """Agrégats et résumés des parties journalisées (`GET /episodes`)."""
    response = httpx.get(f"{api_url}/episodes", timeout=30.0)
    response.raise_for_status()
    return response.json()


@st.cache_data(ttl=300, show_spinner=False)
def get_episode(api_url: str, episode_id: str) -> dict:
    """Déroulé pas à pas d'une partie (`GET /episodes/{id}`), mis en cache."""
    response = httpx.get(f"{api_url}/episodes/{episode_id}", timeout=30.0)
    response.raise_for_status()
    return response.json()


def style_figure(figure: go.Figure, palette: dict, height: int) -> go.Figure:
    """Applique le même habillage sobre à tous les graphiques : fond, axes, légende, marges."""
    figure.update_layout(
        height=height,
        margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=palette["ink"], size=13),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title_text=""),
        bargap=0.25,
    )
    axis = dict(
        showgrid=False, zeroline=False, tickfont=dict(color=palette["muted"]), title_text=""
    )
    figure.update_xaxes(**axis)
    figure.update_yaxes(**axis)
    return figure


def reward_figure(summaries: pd.DataFrame, palette: dict) -> go.Figure:
    """Récompense de chaque partie, dans l'ordre chronologique, face au seuil de réussite."""
    figure = go.Figure()
    for outcome, group in summaries.groupby("outcome", sort=False):
        figure.add_bar(
            x=group["partie"],
            y=group["total_reward"],
            name=f"{OUTCOME_ICONS[outcome]} {outcome}",
            marker_color=palette["outcomes"][outcome],
            marker_cornerradius=4,
            hovertemplate="partie %{x} · %{y:.1f} points<extra></extra>",
        )
    figure.add_hline(
        y=SOLVED_THRESHOLD,
        line_dash="dash",
        line_color=palette["muted"],
        annotation_text="seuil 200",
        annotation_font_color=palette["muted"],
    )
    figure.update_yaxes(showgrid=True, gridcolor=palette["grid"])
    return style_figure(figure, palette, height=320)


def outcome_figure(summaries: pd.DataFrame, palette: dict) -> go.Figure:
    """Part de chaque issue (posé / crash / hors délai) sur l'ensemble des parties."""
    share = summaries["outcome"].value_counts(normalize=True) * 100
    figure = go.Figure()
    for outcome, percentage in share.items():
        figure.add_bar(
            x=[percentage],
            y=["issues"],
            orientation="h",
            name=f"{OUTCOME_ICONS[outcome]} {outcome}",
            marker_color=palette["outcomes"][outcome],
            marker_cornerradius=4,
            marker_line=dict(color=palette["surface"], width=2),
            text=f"{percentage:.0f} %",
            textposition="inside",
            insidetextanchor="middle",
            hovertemplate=f"{outcome} · %{{x:.0f}} %<extra></extra>",
        )
    figure.update_layout(barmode="stack", showlegend=True)
    figure.update_xaxes(visible=False)
    return style_figure(figure, palette, height=170)


def decision_share(details: list[dict], circumstance: str) -> tuple[pd.DataFrame, pd.Series]:
    """Part de chaque action par tranche de circonstance, et nombre de pas dans chaque tranche."""
    index, bins, labels = CIRCUMSTANCES[circumstance]
    steps = pd.DataFrame(
        [
            (step["observation"][index], ACTION_LABELS[step["action"]])
            for detail in details
            for step in detail["trajectory"]
        ],
        columns=["valeur", "action"],
    )
    steps["tranche"] = pd.cut(steps["valeur"], bins=bins, labels=labels)
    share = pd.crosstab(steps["tranche"], steps["action"], normalize="index") * 100
    share = share.reindex(columns=ACTION_ORDER, fill_value=0.0).dropna(how="all")
    counts = steps.groupby("tranche", observed=False).size().reindex(share.index)
    return share, counts  # le nombre de pas relativise les tranches peu fréquentes


def decision_figure(share: pd.DataFrame, counts: pd.Series, palette: dict) -> go.Figure:
    """Graphique empilé : quelle action l'agent choisit dans quelles circonstances."""
    figure = go.Figure()
    for action, color in zip(ACTION_ORDER, palette["actions"], strict=True):
        figure.add_bar(
            x=share[action],
            y=share.index.astype(str),
            orientation="h",
            name=action,
            marker_color=color,
            marker_cornerradius=4,
            marker_line=dict(color=palette["surface"], width=2),
            text=[f"{value:.0f} %" if value >= 8 else "" for value in share[action]],
            textposition="inside",
            insidetextanchor="middle",
            customdata=counts.values,
            hovertemplate=(
                f"%{{y}} · {action} · %{{x:.0f}} % des %{{customdata}} pas<extra></extra>"
            ),
        )
    figure.update_layout(barmode="stack")
    figure.update_xaxes(visible=False)
    return style_figure(figure, palette, height=90 + 60 * len(share))


def main() -> None:
    """Construit le tableau de bord : indicateurs, récompenses, issues, décisions, détail."""
    st.set_page_config(page_title="Eagle-1 — tableau de bord", layout="wide")
    palette = tokens()
    st.title("Eagle-1 — tableau de bord des parties jouées")
    st.caption("Performances du pilote automatique, relues dans le journal des parties via l'API.")

    with st.sidebar:
        st.header("Paramètres")
        api_url = st.text_input("Adresse de l'API", value=API_URL).rstrip("/")
        if st.button("Recharger les données", width="stretch"):
            st.cache_data.clear()

    try:
        data = get_episodes(api_url)
    except httpx.HTTPError:
        st.error("API injoignable.")
        st.code("uv run uvicorn api.main:app --reload --port 8001", language="bash")
        st.stop()

    if data["count"] == 0:
        st.info("Aucune partie journalisée : lancez-en depuis l'interface graphique ou l'API.")
        st.stop()

    summaries = pd.DataFrame(data["episodes"])
    summaries["partie"] = range(1, len(summaries) + 1)

    parties, reward, success, fuel = st.columns(4)
    parties.metric("Parties jouées", data["count"])
    reward.metric("Récompense moyenne", f"{data['mean_reward']:.1f}", f"± {data['std_reward']:.1f}")
    success.metric("Réussites (≥ 200)", f"{data['success_rate'] * 100:.0f} %")
    fuel.metric("Carburant moyen", f"{summaries['fuel_cost'].mean():.1f}")

    reward_column, outcome_column = st.columns([2, 1])
    with reward_column:
        st.subheader("Récompense par partie")
        st.plotly_chart(reward_figure(summaries, palette), theme=None, width="stretch")
    with outcome_column:
        st.subheader("Issues")
        st.plotly_chart(outcome_figure(summaries, palette), theme=None, width="stretch")
        for outcome, count in data["outcomes"].items():
            st.write(f"{OUTCOME_ICONS[outcome]} **{count}** {outcome}")

    st.subheader("Décisions de l'agent selon les circonstances")
    circumstance_column, scope_column = st.columns(2)
    circumstance = circumstance_column.radio(
        "Circonstance", list(CIRCUMSTANCES), horizontal=True, label_visibility="collapsed"
    )
    scope = scope_column.selectbox(
        "Parties analysées",
        ["toutes les parties", *reversed(summaries["episode_id"].tolist())],
        label_visibility="collapsed",
    )
    analysed = summaries["episode_id"].tolist() if scope == "toutes les parties" else [scope]
    with st.spinner("Lecture des déroulés…"):
        details = [get_episode(api_url, episode_id) for episode_id in analysed]
    share, counts = decision_share(details, circumstance)
    st.caption(
        f"Part de chaque moteur par tranche de « {circumstance} » — "
        f"{sum(detail['steps'] for detail in details)} pas analysés"
    )
    st.plotly_chart(decision_figure(share, counts, palette), theme=None, width="stretch")

    with st.expander("Détail des parties"):
        st.dataframe(summaries.set_index("partie"), width="stretch")


if __name__ == "__main__":  # `streamlit run app/dashboard.py` exécute le module comme un script
    main()
