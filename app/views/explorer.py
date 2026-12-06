"""Page: song explorer - look up a song, see its predictions, get recommendations, or try your own audio profile."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

import spotify
import ui
from musicrec.config import AUDIO_FEATURES, GENRE_ORDER, MODEL_FEATURES, SEED
from musicrec.features import GENRE_P_COLS, genre_codes, model_matrix

df = ui.load_data()
genre_model, pop_model, scaler, rec = ui.load_models()
colors = ui.palette()
DEFAULT_W = 0.05

st.title("Song explorer")
st.caption("Pick a song to see what the models predict from its audio, then get similar songs. "
           "Songs from the training set show out-of-fold predictions, so the models never score a song they were fitted on.")

tab_song, tab_own = st.tabs(["Find a song", "Try your own audio profile"])


def player(track_id: str, height: int = 152) -> None:
    components.iframe(spotify.embed_url(track_id), height=height)


def rec_table(recs: pd.DataFrame, closest: list[str]) -> pd.DataFrame:
    out = pd.DataFrame({
        "Song": recs.track_name.values,
        "Artists": recs.artists_clean.values,
        "Genre": recs.macro_genre.values,
        "Similarity": recs.similarity.values,
        "Popularity": recs.popularity.values,
        "Most alike on": closest,
    })
    return out


def show_recs(recs: pd.DataFrame, z: np.ndarray, key: str) -> None:
    idx = recs.index.to_numpy()
    closest = rec.closest_features(z, idx)
    st.dataframe(rec_table(recs, closest).style.format({"Similarity": "{:.3f}"}),
                 hide_index=True, use_container_width=True)
    pick = st.selectbox("Listen to a recommendation", recs.label.tolist(), key=f"{key}_pick")
    player(recs.loc[recs.label == pick, "track_id"].iloc[0])


def get_recs(z: np.ndarray, pred_code: int, w: float, k: int, exclude_key=None) -> pd.DataFrame:
    idx, sim = rec.recommend_z(z, pred_code, k=k, genre_weight=w, exclude_key=exclude_key)
    out = rec.pool.iloc[idx].copy()
    out["similarity"] = sim
    out.index = idx          # keep pool row positions for closest_features
    return out


def proba_bar(proba: np.ndarray, key: str) -> None:
    fig = go.Figure(go.Bar(y=GENRE_ORDER, x=proba, orientation="h", marker_color=[colors[g] for g in GENRE_ORDER],
                           text=[f"{v:.0%}" for v in proba], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: %{x:.1%}<extra></extra>"))
    ui.style(fig, 300, legend=False)
    fig.update_yaxes(autorange="reversed")
    fig.update_xaxes(range=[0, 1.1], showticklabels=False)
    ui.show(fig, key)


# ------------------------------------------------------------------ find a song
with tab_song:
    q = st.text_input("Search by title or artist", placeholder="e.g. bohemian rhapsody", key="q")
    cand = df[df.label_lower.str.contains(q.lower().strip(), regex=False)] if q.strip() else df
    cand = cand.sort_values("popularity", ascending=False).head(50)
    if cand.empty:
        st.info("No songs match that search.")
        st.stop()
    label = st.selectbox(f"Matching songs ({len(cand)} shown, most popular first)", cand.label.tolist(), key="sel")
    row = cand[cand.label == label].iloc[0]

    left, right = st.columns([2, 3])
    with left:
        player(row.track_id, 352)
        meta = spotify.fetch_track_meta(row.track_id)
        if meta:
            st.caption(f"Album: {meta['album']}  ·  Released: {meta['release_date']}  ·  Spotify popularity today: {meta['popularity']}")
        st.link_button("Open in Spotify", spotify.open_url(row.track_id))
    with right:
        c = st.columns(4)
        c[0].metric("Actual genre", row.macro_genre)
        c[1].metric("Predicted genre", row.pred_genre, f"{row.pred_genre_prob:.0%} confident", delta_color="off")
        c[2].metric("Actual popularity", f"{int(row.popularity)}")
        c[3].metric("Predicted popularity", f"{row.pred_popularity:.0f}", f"{row.pred_popularity - row.popularity:+.0f} vs actual", delta_color="off")
        st.caption(f"Split: {'unseen test artist' if row.split == 'test' else 'training set (out-of-fold prediction)'}"
                   + ("  ·  label is ambiguous (song appears under several macro genres)" if row.genre_ambiguous else ""))
        st.markdown("**Genre probabilities**")
        proba_bar(row[GENRE_P_COLS].to_numpy(dtype=float), "song_proba")

    st.markdown("**Audio profile** (standard deviations from the average song)")
    mu, sd = df[AUDIO_FEATURES].mean(), df[AUDIO_FEATURES].std()
    zf = ((row[AUDIO_FEATURES].astype(float) - mu) / sd)
    fig = go.Figure(go.Bar(x=AUDIO_FEATURES, y=zf.values, marker_color=[ui.accent() if v >= 0 else ui.negative() for v in zf.values],
                           hovertemplate="%{x}: %{y:.2f} std<extra></extra>"))
    ui.style(fig, 260, legend=False)
    ui.show(fig, "song_profile")

    st.subheader("Similar songs")
    w = st.slider("Genre boost (0 = audio similarity only)", 0.0, 0.5, DEFAULT_W, 0.05, key="w_song")
    z = rec.scale(pd.DataFrame([row]))[0]
    recs = get_recs(z, GENRE_ORDER.index(row.pred_genre), w, 10, exclude_key=row.song_key)
    show_recs(recs, z, "song")

    st.markdown("**Where it sits on the map**")
    ui.show(ui.map_figure(ui.map_sample(), "pred_genre", highlight=(row.umap_x, row.umap_y, row.label),
                          recs=recs, height=520), "song_map")

# ------------------------------------------------------------------ try your own
with tab_own:
    st.write("Set an audio profile and the models predict genre and popularity, then recommend similar songs. "
             "Start from a real song if you like.")
    start = st.selectbox("Start from", ["Average song"] + df[df.split == "train"].sort_values("popularity", ascending=False).label.head(200).tolist(), key="own_start")
    base = df[MODEL_FEATURES].median() if start == "Average song" else df.loc[df.label == start, MODEL_FEATURES].iloc[0]
    reset = start  # sliders are keyed on the starting point so they reset when it changes

    vals = {}
    cols = st.columns(3)
    for i, f in enumerate(AUDIO_FEATURES):
        lo, hi = float(df[f].quantile(0.001)), float(df[f].quantile(0.999))
        vals[f] = cols[i % 3].slider(f, lo, hi, float(np.clip(base[f], lo, hi)), key=f"own_{f}_{reset}")
    cols2 = st.columns(4)
    vals["duration_min"] = cols2[0].slider("duration (min)", 0.5, 10.0, float(np.clip(base["duration_min"], 0.5, 10.0)), key=f"own_dur_{reset}")
    vals["explicit"] = int(cols2[1].checkbox("explicit", bool(base["explicit"]), key=f"own_exp_{reset}"))
    vals["mode"] = cols2[2].selectbox("mode", [0, 1], index=int(base["mode"]), format_func=lambda v: "major" if v else "minor", key=f"own_mode_{reset}")
    vals["key"] = cols2[3].selectbox("key", list(range(12)), index=int(base["key"]), key=f"own_key_{reset}")
    vals["time_signature"] = st.selectbox("time signature", [1, 3, 4, 5, 7], index=[1, 3, 4, 5, 7].index(int(base["time_signature"])) if int(base["time_signature"]) in [1, 3, 4, 5, 7] else 2, key=f"own_ts_{reset}")

    one = pd.DataFrame([vals])
    proba = genre_model.predict_proba(model_matrix(one))
    pred_pop = float(np.clip(pop_model.predict(model_matrix(one, proba))[0], 0, 100))
    pred_code = int(proba.argmax())

    a, b = st.columns([2, 3])
    with a:
        st.metric("Predicted genre", GENRE_ORDER[pred_code], f"{proba.max():.0%} confident", delta_color="off")
        st.metric("Predicted popularity", f"{pred_pop:.0f} / 100")
        st.caption("Popularity from audio alone is a rough guess; see the Models page for how rough.")
    with b:
        proba_bar(proba[0], "own_proba")

    st.subheader("Similar songs")
    w2 = st.slider("Genre boost (0 = audio similarity only)", 0.0, 0.5, DEFAULT_W, 0.05, key="w_own")
    z = rec.scale(one)[0]
    recs = get_recs(z, pred_code, w2, 10)
    show_recs(recs, z, "own")

    x, y = ui.place_on_map(rec, z)
    ui.show(ui.map_figure(ui.map_sample(), "pred_genre", highlight=(x, y, "Your profile"), recs=recs, height=520), "own_map")
