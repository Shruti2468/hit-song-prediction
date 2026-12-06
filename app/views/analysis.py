"""Page: basic data analysis of the dataset."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import ui
from musicrec.config import AUDIO_FEATURES, GENRE_MAP, GENRE_ORDER

df = ui.load_data()
metrics = ui.load_metrics()
log = metrics["cleaning"]
colors = ui.palette()

st.title("Dataset analysis")
st.caption("Spotify tracks dataset (114,000 rows, 114 raw genres), cleaned to one row per unique song.")

# ------------------------------------------------------------------ headline numbers
c = st.columns(5)
c[0].metric("Unique songs", f"{log['n_tracks']:,}")
c[1].metric("Artists", f"{log['n_artists']:,}")
c[2].metric("Genres", f"{len(GENRE_ORDER)}", help=f"{sum(len(v) for v in GENRE_MAP.values())} of "
                                                  f"{log['raw_genres']} raw genres grouped into 8")
c[3].metric("Training songs", f"{log['n_train']:,}")
c[4].metric("Unseen test songs", f"{log['n_test']:,}", help="Artists in the test set never appear in training.")

# ------------------------------------------------------------------ cleaning funnel
st.subheader("From raw rows to unique songs")
steps = pd.DataFrame(log["steps"])
steps["removed"] = (-steps.rows.diff()).fillna(0).astype(int)
left, right = st.columns([3, 2])
with left:
    fig = go.Figure(go.Bar(
        y=steps.step.str.replace(r" \(.*\)", "", regex=True), x=steps.rows, orientation="h",
        marker_color=ui.accent(), text=[f"{v:,}" for v in steps.rows], textposition="outside",
        hovertemplate="%{y}<br>%{x:,} rows<extra></extra>", cliponaxis=False,
    ))
    ui.style(fig, 300, legend=False)
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(range=[0, steps.rows.max() * 1.18], showticklabels=False)
    ui.show(fig, "funnel")
with right:
    st.dataframe(steps.rename(columns={"step": "Step", "rows": "Rows left", "removed": "Removed"}),
                 hide_index=True, use_container_width=True)
    st.caption(f"Many songs appear under several genres, and as both single and album version. "
               f"{log['ambiguous_share']:.1%} of songs fall under more than one macro genre "
               f"(labelled with the most frequent one).")

# ------------------------------------------------------------------ genres + popularity
st.subheader("Genres and popularity")
a, b = st.columns(2)
with a:
    counts = df.macro_genre.value_counts().reindex(GENRE_ORDER)
    fig = go.Figure(go.Bar(
        y=counts.index, x=counts.values, orientation="h", marker_color=[colors[g] for g in counts.index],
        text=[f"{v:,}" for v in counts.values], textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{x:,} songs<extra></extra>"))
    ui.style(fig, 340, legend=False)
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(range=[0, counts.max() * 1.2], showticklabels=False)
    st.markdown("**Songs per genre**")
    ui.show(fig, "genre_counts")
    st.caption("The source sampled genres evenly, so these counts are not real-world genre popularity. "
               "Hip-Hop & R&B has only two raw genres and is the smallest class.")
with b:
    order = df.groupby("macro_genre").popularity.median().sort_values().index
    fig = go.Figure()
    for g in order:
        fig.add_trace(go.Box(x=df.popularity[df.macro_genre == g], name=g, marker_color=ui.accent(),
                             line_width=1.5, boxpoints=False, showlegend=False,
                             hovertemplate="%{x}<extra>" + g + "</extra>"))
    ui.style(fig, 340, legend=False)
    fig.update_xaxes(title="Popularity (0-100)")
    st.markdown("**Popularity by genre**")
    ui.show(fig, "pop_box")
    st.caption(f"Median popularity differs by genre. {log['popularity_zero_share']:.1%} of songs have popularity 0.")

# ------------------------------------------------------------------ feature distributions
st.subheader("Audio feature distributions")
cmp = st.selectbox("Compare with a genre", ["None"] + GENRE_ORDER, index=0)
feats = AUDIO_FEATURES
fig = make_subplots(rows=3, cols=3, subplot_titles=feats, vertical_spacing=0.12, horizontal_spacing=0.06)
for i, f in enumerate(feats):
    r, cidx = i // 3 + 1, i % 3 + 1
    lo, hi = df[f].quantile([0.005, 0.995])
    bins = dict(start=float(lo), end=float(hi), size=float((hi - lo) / 30))
    fig.add_trace(go.Histogram(x=df[f], xbins=bins, histnorm="probability density", name="All songs",
                               marker_color=ui.GRAY, opacity=0.9, showlegend=(i == 0)), row=r, col=cidx)
    if cmp != "None":
        fig.add_trace(go.Histogram(x=df[f][df.macro_genre == cmp], xbins=bins, histnorm="probability density",
                                   name=cmp, marker_color=colors[cmp], opacity=0.65, showlegend=(i == 0)),
                      row=r, col=cidx)
fig.update_layout(barmode="overlay", bargap=0.02)
ui.style(fig, 520, legend=cmp != "None")
fig.update_yaxes(showticklabels=False)
ui.show(fig, "distributions")

# ------------------------------------------------------------------ correlations + genre profile
st.subheader("Relationships")
a, b = st.columns(2)
with a:
    cols = AUDIO_FEATURES + ["duration_min", "popularity"]
    corr = df[cols].corr()
    fig = go.Figure(go.Heatmap(
        z=corr.values, x=cols, y=cols, zmin=-1, zmax=1, colorscale=ui.diverging_scale(),
        text=np.round(corr.values, 2), texttemplate="%{text}", textfont=dict(size=10),
        hovertemplate="%{y} vs %{x}: %{z:.2f}<extra></extra>", colorbar=dict(thickness=10, len=0.8)))
    ui.style(fig, 460, legend=False)
    fig.update_yaxes(autorange="reversed")
    st.markdown("**Correlation of features and popularity**")
    ui.show(fig, "corr")
    st.caption("Popularity correlates only weakly with any single audio feature, which already hints that "
               "popularity prediction from audio is hard.")
with b:
    prof = ui.genre_profile()
    z = (prof - df[AUDIO_FEATURES].mean()) / df[AUDIO_FEATURES].std()
    fig = go.Figure(go.Heatmap(
        z=z.values, x=AUDIO_FEATURES, y=GENRE_ORDER, zmin=-1.2, zmax=1.2, colorscale=ui.diverging_scale(),
        text=np.round(z.values, 2), texttemplate="%{text}", textfont=dict(size=10),
        hovertemplate="%{y}, %{x}: %{z:.2f} std from average<extra></extra>", colorbar=dict(thickness=10, len=0.8)))
    ui.style(fig, 460, legend=False)
    fig.update_yaxes(autorange="reversed")
    st.markdown("**Genre profiles** (mean feature, in standard deviations from the overall mean)")
    ui.show(fig, "profile")
    st.caption("Classical & Ambient is quiet and acoustic, Hip-Hop & R&B is speech-heavy, "
               "Electronic is loud and energetic.")

with st.expander("Browse the cleaned data"):
    show_cols = ["track_name", "artists_clean", "macro_genre", "popularity"] + AUDIO_FEATURES
    st.dataframe(df[show_cols].sample(500, random_state=1).rename(columns={"artists_clean": "artists"}),
                 hide_index=True, use_container_width=True)
