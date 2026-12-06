"""Page: model results - cluster map, genre classifier, popularity regressor, recommender."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import ui
from musicrec.config import GENRE_ORDER
from musicrec.features import pretty_feature

df = ui.load_data()
m = ui.load_metrics()
g, p, mp, r = m["genre"], m["popularity"], m["map"], m["recommender"]
colors = ui.palette()

st.title("Models and map")
st.caption("Every number on this page comes from songs by artists the models never saw during training.")

default_w = 0.05
best = next(x for x in r["by_genre_weight"] if x["genre_weight"] == default_w)
c = st.columns(4)
c[0].metric("Genre accuracy", f"{g['lgbm']['accuracy']:.1%}", f"{g['lgbm']['accuracy'] - g['majority']['accuracy']:+.1%} vs majority guess")
c[1].metric("Genre macro-F1", f"{g['lgbm']['macro_f1']:.2f}", f"{g['lgbm']['macro_f1'] - g['logreg']['macro_f1']:+.2f} vs logistic regression")
c[2].metric("Popularity error (MAE)", f"{p['final']['mae']:.1f} pts", f"{p['final']['mae'] - p['ablation']['Predict the training mean']['mae']:+.1f} vs mean guess", delta_color="inverse")
c[3].metric("Recommender hit@10", f"{best['hit_at_10']:.1%}", f"{best['hit_at_10'] - r['random_hit_at_10']:+.1%} vs random", help="Share of the 10 recommended songs with the same genre as the query song.")

tab_map, tab_genre, tab_pop, tab_rec = st.tabs(["Cluster map", "Genre classifier", "Popularity", "Recommender"])

# ------------------------------------------------------------------ cluster map
with tab_map:
    l, rgt = st.columns([2, 3])
    which = l.radio("Songs shown", ["Training songs", "Unseen test songs"], horizontal=True)
    by = rgt.radio("Colour by", ["Predicted genre", "Actual genre"], horizontal=True)
    pts = ui.map_sample() if which == "Training songs" else df[df.split == "test"]
    col = "pred_genre" if by == "Predicted genre" else "macro_genre"
    ui.show(ui.map_figure(pts, col, height=600), "map")
    st.caption(
        f"2D map (UMAP) of 10 audio features, fitted on training songs only. Unseen songs are placed on the fitted map. "
        f"Training songs show out-of-fold predictions. Reading the 2D map with a 15-nearest-neighbour vote recovers the genre of "
        f"unseen songs {mp['knn_accuracy_2d']:.1%} of the time, versus {mp['knn_accuracy_full']:.1%} using all features: "
        f"the 2D view loses some structure, and genres overlap heavily in audio space.")

# ------------------------------------------------------------------ genre classifier
with tab_genre:
    a, b = st.columns([2, 3])
    with a:
        st.markdown("**Model comparison (unseen artists)**")
        tbl = pd.DataFrame({
            "Model": ["Always the most common genre", "Logistic regression", "LightGBM (final)"],
            "Accuracy": [g["majority"]["accuracy"], g["logreg"]["accuracy"], g["lgbm"]["accuracy"]],
            "Macro-F1": [g["majority"]["macro_f1"], g["logreg"]["macro_f1"], g["lgbm"]["macro_f1"]]})
        st.dataframe(tbl.style.format({"Accuracy": "{:.1%}", "Macro-F1": "{:.3f}"}), hide_index=True, use_container_width=True)
        st.caption(f"Cross-validated on training artists: accuracy {g['lgbm_cv']['accuracy']:.1%}, macro-F1 {g['lgbm_cv']['macro_f1']:.3f}. "
                   f"On songs with an unambiguous genre label: accuracy {g['lgbm_unambiguous']['accuracy']:.1%}.")
        st.markdown("**F1 per genre**")
        f1 = [g["per_class"][k]["f1-score"] for k in GENRE_ORDER]
        fig = go.Figure(go.Bar(y=GENRE_ORDER, x=f1, orientation="h", marker_color=[colors[k] for k in GENRE_ORDER],
                               text=[f"{v:.2f}" for v in f1], textposition="outside", cliponaxis=False,
                               hovertemplate="%{y}: F1 %{x:.2f}<extra></extra>"))
        ui.style(fig, 300, legend=False)
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(range=[0, 1], showticklabels=False)
        ui.show(fig, "f1")
    with b:
        st.markdown("**Confusion matrix** (share of each actual genre predicted as each genre)")
        z = np.array(g["confusion"])
        fig = go.Figure(go.Heatmap(
            z=z, x=GENRE_ORDER, y=GENRE_ORDER, zmin=0, zmax=1, colorscale=ui.sequential_scale(),
            text=np.round(z * 100).astype(int), texttemplate="%{text}%", textfont=dict(size=11),
            hovertemplate="actual %{y}<br>predicted %{x}: %{z:.0%}<extra></extra>", colorbar=dict(thickness=10, len=0.8)))
        ui.style(fig, 470, legend=False)
        fig.update_yaxes(autorange="reversed", title="Actual")
        fig.update_xaxes(title="Predicted", side="bottom")
        ui.show(fig, "confusion")
    st.caption("Classical & Ambient and Electronic are separable from audio. Hip-Hop & R&B, Jazz, Blues & Soul and Pop are often "
               "confused with neighbouring genres, and Hip-Hop & R&B has few training songs.")

# ------------------------------------------------------------------ popularity
with tab_pop:
    a, b = st.columns(2)
    abl = p["ablation"]
    with a:
        st.markdown("**Does each feature group help?** (mean absolute error, lower is better)")
        names = list(abl.keys())
        maes = [abl[k]["mae"] for k in names]
        cols = [ui.accent() if k == names[-1] else ui.GRAY for k in names]
        fig = go.Figure(go.Bar(y=names, x=maes, orientation="h", marker_color=cols,
                               text=[f"{v:.1f}" for v in maes], textposition="outside", cliponaxis=False,
                               hovertemplate="%{y}: MAE %{x:.2f}<extra></extra>"))
        ui.style(fig, 280, legend=False)
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(range=[0, max(maes) * 1.15], showticklabels=False)
        ui.show(fig, "ablation")
        f = p["final"]
        st.caption(f"Final model: MAE {f['mae']:.1f}, R2 {f['r2']:.2f}, Spearman {f['spearman']:.2f}. "
                   f"Excluding songs with popularity 0: MAE {p['final_nonzero']['mae']:.1f}, R2 {p['final_nonzero']['r2']:.2f}. "
                   f"Predicted genre adds almost nothing on top of the audio features, because they already encode genre.")
    with b:
        st.markdown("**What drives the prediction** (mean absolute contribution, popularity points)")
        imp = pd.Series(p["importance"]).sort_values(ascending=False).head(12)
        fig = go.Figure(go.Bar(y=[pretty_feature(k) for k in imp.index], x=imp.values, orientation="h",
                               marker_color=ui.accent(), text=[f"{v:.1f}" for v in imp.values],
                               textposition="outside", cliponaxis=False,
                               hovertemplate="%{y}: %{x:.2f} points<extra></extra>"))
        ui.style(fig, 280, legend=False)
        fig.update_yaxes(autorange="reversed")
        fig.update_xaxes(range=[0, imp.max() * 1.15], showticklabels=False)
        ui.show(fig, "importance")

    st.markdown("**Predicted vs actual popularity (unseen test songs)**")
    te = df[df.split == "test"]
    fig = go.Figure(go.Histogram2d(
        x=te.popularity, y=te.pred_popularity, xbins=dict(start=0, end=100, size=4), ybins=dict(start=0, end=100, size=4),
        colorscale=ui.sequential_scale(), colorbar=dict(thickness=10, title="songs"),
        hovertemplate="actual %{x}<br>predicted %{y}<br>%{z} songs<extra></extra>"))
    fig.add_trace(go.Scatter(x=[0, 100], y=[0, 100], mode="lines", name="Perfect prediction",
                             line=dict(color=ui.ink(), width=1.5, dash="dash")))
    ui.style(fig, 420, legend=True)
    fig.update_xaxes(title="Actual popularity", range=[0, 100])
    fig.update_yaxes(title="Predicted popularity", range=[0, 100])
    ui.show(fig, "pred_vs_actual")
    st.caption("Predictions are pulled towards the average: audio alone explains a modest share of popularity, because "
               "popularity also depends on the artist, marketing and playlists, none of which are in this dataset.")

# ------------------------------------------------------------------ recommender
with tab_rec:
    rows = pd.DataFrame(r["by_genre_weight"])
    a, b = st.columns([3, 2])
    with a:
        st.markdown("**Do recommendations match the query song's genre?** (hit@10 on unseen songs)")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=rows.genre_weight, y=rows.hit_at_10, mode="lines+markers", name="Similarity + genre boost",
                                 line=dict(color=ui.accent(), width=2), marker=dict(size=8, color=ui.accent(), line=dict(width=2, color=ui.surface())),
                                 hovertemplate="boost %{x}: %{y:.1%}<extra></extra>"))
        fig.add_hline(y=r["random_hit_at_10"], line=dict(color=ui.GRAY, width=1.5, dash="dash"),
                      annotation_text="Random songs", annotation_position="bottom right")
        ui.style(fig, 340, legend=True)
        fig.update_xaxes(title="Genre boost weight (0 = audio similarity only)")
        fig.update_yaxes(title="Share of top 10 in the same genre", tickformat=".0%", range=[0, 0.7])
        ui.show(fig, "rec_curve")
    with b:
        st.markdown("**Details**")
        show = rows.rename(columns={"genre_weight": "Boost", "hit_at_10": "Hit@10", "mean_similarity": "Similarity",
                                    "unique_artists": "Artists in top 10", "mean_popularity": "Avg popularity"})
        st.dataframe(show.style.format({"Boost": "{:.2f}", "Hit@10": "{:.1%}", "Similarity": "{:.3f}",
                                        "Artists in top 10": "{:.1f}", "Avg popularity": "{:.1f}"}),
                     hide_index=True, use_container_width=True)
    st.caption(f"{r['n_queries']:,} unseen songs queried against a catalogue of {r['pool_size']:,} training songs. "
               f"Cosine similarity on 10 standardised audio features, at most two songs per artist. "
               f"A boost for the predicted genre lifts hit@10 quickly and then saturates, so the default is {default_w}.")
