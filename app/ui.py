"""Shared loaders, theme helpers and chart builders for the Streamlit app."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import json

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from musicrec.config import ART, AUDIO_FEATURES, GENRE_ORDER, PALETTE_DARK, PALETTE_LIGHT, SEED
from musicrec.recommend import Recommender

BLUE, BLUE_DARK = "#2a78d6", "#3987e5"
RED, RED_DARK = "#e34948", "#e66767"
GRAY = "#b4b2a9"


# ----------------------------------------------------------------------------- theme
def is_dark() -> bool:
    try:
        return st.context.theme.type == "dark"
    except Exception:
        return False


def palette() -> dict[str, str]:
    """Fixed hue per genre (color follows the entity, never its rank)."""
    return dict(zip(GENRE_ORDER, PALETTE_DARK if is_dark() else PALETTE_LIGHT))


def accent() -> str:
    return BLUE_DARK if is_dark() else BLUE


def negative() -> str:
    return RED_DARK if is_dark() else RED


def ink() -> str:
    return "#f0efec" if is_dark() else "#0b0b0b"


def surface() -> str:
    return "#0e1117" if is_dark() else "#ffffff"


def diverging_scale() -> list:
    mid = "#383835" if is_dark() else "#f0efec"
    return [[0, accent()], [0.5, mid], [1, negative()]]


def sequential_scale() -> list:
    low = "#1b2a3d" if is_dark() else "#eaf2fb"
    return [[0, low], [1, accent()]]


def style(fig: go.Figure, height: int = 380, legend: bool = True) -> go.Figure:
    grid = "rgba(128,128,120,0.22)"
    fig.update_layout(
        height=height, margin=dict(l=0, r=0, t=10, b=0), showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, itemsizing="constant"),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        hoverlabel=dict(font_size=13),
    )
    fig.update_xaxes(gridcolor=grid, zerolinecolor=grid)
    fig.update_yaxes(gridcolor=grid, zerolinecolor=grid)
    return fig


def show(fig: go.Figure, key: str | None = None) -> None:
    st.plotly_chart(fig, use_container_width=True, key=key, config={"displaylogo": False})


# ----------------------------------------------------------------------------- data
def _need_artifacts() -> None:
    if not (ART / "predictions.parquet").exists():
        st.error("No trained artifacts found. Run `python -m musicrec.pipeline` from the project folder first.")
        st.stop()


@st.cache_resource(show_spinner="Loading songs...")
def load_data() -> pd.DataFrame:
    """Songs + predictions in one table. Treat as read-only (shared between sessions)."""
    _need_artifacts()
    tracks = pd.read_parquet(ART / "tracks.parquet")
    pred = pd.read_parquet(ART / "predictions.parquet")
    assert (tracks.song_key.values == pred.song_key.values).all(), "artifacts out of sync - rerun the pipeline"
    df = pd.concat([tracks, pred.drop(columns="song_key")], axis=1)
    df["artists_clean"] = df.artists.str.replace(";", ", ", regex=False)
    df["label"] = df.track_name + " - " + df.artists_clean
    df["label_lower"] = df.label.str.lower()
    return df


@st.cache_data
def load_metrics() -> dict:
    _need_artifacts()
    return json.loads((ART / "metrics.json").read_text())


@st.cache_resource(show_spinner="Loading models...")
def load_models():
    df = load_data()
    genre = joblib.load(ART / "genre_model.joblib")
    pop = joblib.load(ART / "popularity_model.joblib")
    scaler = joblib.load(ART / "scaler.joblib")
    rec = Recommender(df[df.split == "train"], scaler)
    return genre, pop, scaler, rec


@st.cache_data
def genre_profile() -> pd.DataFrame:
    """Mean audio features per genre (training songs)."""
    df = load_data()
    return df[df.split == "train"].groupby("macro_genre")[AUDIO_FEATURES].mean().reindex(GENRE_ORDER)


@st.cache_data
def map_sample(n: int = 12000) -> pd.DataFrame:
    """Random training songs drawn on the map (all 59k would be slow in the browser)."""
    df = load_data()
    tr = df[df.split == "train"]
    return tr.sample(n=min(n, len(tr)), random_state=SEED)


def place_on_map(rec: Recommender, z: np.ndarray, k: int = 15) -> tuple[float, float]:
    """Position of a new song = distance-weighted mean of its k nearest neighbours on the map."""
    d = np.linalg.norm(rec.Z - z, axis=1)
    idx = np.argpartition(d, k)[:k]
    w = 1.0 / (d[idx] + 1e-3)
    xy = rec.pool.iloc[idx][["umap_x", "umap_y"]].to_numpy()
    x, y = (xy * w[:, None]).sum(0) / w.sum()
    return float(x), float(y)


# ----------------------------------------------------------------------------- charts
def map_figure(points: pd.DataFrame, color_col: str, highlight=None, recs: pd.DataFrame | None = None,
               height: int = 560) -> go.Figure:
    """2D song map coloured by genre. `highlight` = (x, y, label); `recs` has umap_x/umap_y/label."""
    colors = palette()
    fig = go.Figure()
    for g in GENRE_ORDER:
        s = points[points[color_col] == g]
        fig.add_trace(go.Scattergl(
            x=s.umap_x, y=s.umap_y, mode="markers", name=g,
            marker=dict(size=4, color=colors[g], opacity=0.5),
            text=s.label, customdata=np.c_[s.macro_genre, s.pred_genre, s.popularity],
            hovertemplate="%{text}<br>actual: %{customdata[0]}<br>predicted: %{customdata[1]}"
                          "<br>popularity: %{customdata[2]}<extra></extra>",
        ))
    bg = "rgba(14,17,23,0.75)" if is_dark() else "rgba(255,255,255,0.75)"
    for g in GENRE_ORDER:                                     # direct labels at each group's median
        s = points[points[color_col] == g]
        if len(s):
            fig.add_annotation(x=s.umap_x.median(), y=s.umap_y.median(), text=g, showarrow=False,
                               font=dict(size=12, color=ink()), bgcolor=bg, borderpad=2)
    if recs is not None and len(recs):
        fig.add_trace(go.Scatter(
            x=recs.umap_x, y=recs.umap_y, mode="markers", name="Recommended",
            marker=dict(symbol="diamond", size=11, color=surface(), line=dict(width=2, color=ink())),
            text=recs.label, hovertemplate="%{text}<extra>recommended</extra>"))
    if highlight is not None:
        hx, hy, hlabel = highlight
        fig.add_trace(go.Scatter(
            x=[hx], y=[hy], mode="markers", name="Selected song",
            marker=dict(symbol="star", size=20, color=ink(), line=dict(width=2.5, color=surface())),
            text=[hlabel], hovertemplate="%{text}<extra>selected</extra>"))
    style(fig, height)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return fig
