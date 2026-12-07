"""Streamlit dashboard: predicts the genre and popularity of a song from dataset.csv and shows
where it stands among all songs in ultimate_dataset.csv.

Run:    streamlit run dashboard.py
Needs:  pip install streamlit plotly pandas numpy scipy scikit-learn lightgbm joblib librosa requests
Files in the data folder:
    dataset.csv, ultimate_dataset.csv,
    genre_predictor.joblib       (python genre_predictor.py)
    popularity_model.joblib      (python popularity_model.py)  or popularity_tier_model.joblib
"""
import os
import re
import tempfile
from difflib import SequenceMatcher
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from scipy.special import softmax
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

DATA = Path(os.environ.get(
    "MUSIC_DATA_DIR", r"C:\Users\shruti suresh\OneDrive\Desktop\Data mining\fourth\data"))
GENRE_MODEL = DATA / "genre_predictor.joblib"
POP_MODELS = [DATA / "popularity_model.joblib", DATA / "popularity_tier_model.joblib"]
GENRE_TEMPERATURE = 1.15          # same value the genre model was calibrated with
API = "https://api.deezer.com"
RECORD_TYPES = ["album", "single", "ep", "compile"]
TITLE_RE = r"remix|live|acoustic|version|feat|remaster|edit|cover"
PROFILE = ["danceability", "energy", "valence", "acousticness", "instrumentalness",
           "speechiness", "liveness"]
TIER_NAMES = ["Low", "Medium", "High"]


# ------------------------------------------------------------------ data
@st.cache_data(show_spinner="Loading dataset.csv ...")
def load_original():
    raw = pd.read_csv(DATA / "dataset.csv").drop(columns="Unnamed: 0", errors="ignore")
    genres = raw.groupby("track_id").track_genre.agg(lambda s: ", ".join(sorted(set(s))))
    songs = raw.drop_duplicates("track_id").copy()
    songs["dataset_genres"] = songs.track_id.map(genres)
    songs["search_text"] = (songs.track_name.astype(str) + " " + songs.artists.astype(str)).str.lower()
    return songs.reset_index(drop=True)


def add_title_features(df):
    df = df.copy()
    df["explicit"] = df.explicit.astype(int)
    df["n_artists"] = df.artists.str.count(";") + 1
    df["title_len"] = df.track_name.str.len()
    df["title_words"] = df.track_name.str.split().str.len()
    df["title_flag"] = df.track_name.str.contains(TITLE_RE, case=False).astype(int)
    return df


@st.cache_data(show_spinner="Loading ultimate_dataset.csv ...")
def load_ultimate():
    df = pd.read_csv(DATA / "ultimate_dataset.csv").drop(columns="Unnamed: 0", errors="ignore")
    df = add_title_features(df)
    good = (df.deezer_found == 1) & (df.duration_gap_s < 10)      # Deezer match is the same version
    df["artist_fans_log"] = np.log1p(df.artist_fans)
    df["release_year_dz"] = df.release_year.where(good)
    df["album_nb_tracks_dz"] = df.album_nb_tracks.where(good)
    rtype = df.record_type.where(good)
    rt = pd.DataFrame({f"rt_{t}": (rtype == t).astype(int) for t in RECORD_TYPES})
    return pd.concat([df, rt], axis=1)


def audio_columns(df):
    return [c for c in df.columns if c.endswith(("_mean", "_std"))]


@st.cache_resource(show_spinner="Loading the trained models ...")
def load_models():
    genre = joblib.load(GENRE_MODEL)
    pop = next((joblib.load(p) for p in POP_MODELS if p.exists()), None)
    return genre, pop


@st.cache_resource(show_spinner="Building the song map ...")
def build_space():
    ult = load_ultimate()
    audio = audio_columns(ult)
    scaler = StandardScaler().fit(ult[audio])
    Z = scaler.transform(ult[audio])
    pca = PCA(2, random_state=0).fit(Z)
    nn = NearestNeighbors(n_neighbors=9).fit(Z)
    return audio, scaler, pca, nn, pca.transform(Z)


# -------------------------------------------------- Deezer lookup (songs not in ultimate)
def sim(a, b):
    return SequenceMatcher(None, str(a).lower(), str(b).lower()).ratio()


def clean(s):
    return re.sub(r"\(.*?\)|\[.*?\]| - .*", "", str(s)).strip() or str(s)


def deezer_get(path, **params):
    r = requests.get(f"{API}/{path}", params=params, timeout=20)
    body = r.json()
    return None if "error" in body else body


def find_track(artist, title):
    for q in (f'artist:"{artist}" track:"{clean(title)}"', f"{artist} {clean(title)}"):
        hits = (deezer_get("search", q=q, limit=10) or {}).get("data", [])
        scored = [(sim(clean(title), clean(h["title"])) + sim(artist, h["artist"]["name"]), h)
                  for h in hits if h.get("preview")]
        scored = [s for s in scored if s[0] >= 1.2]
        if scored:
            return max(scored, key=lambda s: s[0])[1]
    return None


def mp3_features(path):
    import librosa                                   # same features as extract_features.py
    y, sr = librosa.load(path, sr=22050, mono=True)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    feats = {
        "mfcc": mfcc,
        "mfcc_delta": librosa.feature.delta(mfcc),
        "chroma": librosa.feature.chroma_stft(y=y, sr=sr),
        "contrast": librosa.feature.spectral_contrast(y=y, sr=sr),
        "centroid": librosa.feature.spectral_centroid(y=y, sr=sr),
        "bandwidth": librosa.feature.spectral_bandwidth(y=y, sr=sr),
        "rolloff": librosa.feature.spectral_rolloff(y=y, sr=sr),
        "flatness": librosa.feature.spectral_flatness(y=y),
        "zcr": librosa.feature.zero_crossing_rate(y),
        "rms": librosa.feature.rms(y=y),
        "onset": librosa.onset.onset_strength(y=y, sr=sr)[None, :],
    }
    row = {}
    for name, m in feats.items():
        for i, v in enumerate(m):
            row[f"{name}{i}_mean"] = np.mean(v)
            row[f"{name}{i}_std"] = np.std(v)
    return row


@st.cache_data(show_spinner="This song has no stored audio features. Fetching its Deezer preview ...")
def live_row(track_id, artists, track_name, duration_ms, explicit):
    """Feature row for a song that is not in ultimate_dataset.csv. Returns (row, message)."""
    try:
        hit = find_track(str(artists).split(";")[0], track_name)
        if not hit:
            return None, "No matching Deezer track with a 30-second preview was found."
        art = deezer_get(f"artist/{hit['artist']['id']}") or {}
        alb = deezer_get(f"album/{hit['album']['id']}") or {}
        with tempfile.TemporaryDirectory() as tmp:
            mp3 = Path(tmp) / "preview.mp3"
            mp3.write_bytes(requests.get(hit["preview"], timeout=30).content)
            row = mp3_features(str(mp3))
    except Exception as e:                           # network, missing librosa, ...
        return None, f"Could not analyse the Deezer preview: {e}"

    good = abs(hit["duration"] - duration_ms / 1000) < 10
    year = re.search(r"(\d{4})", str(alb.get("release_date", "")))
    row.update({
        "duration_ms": duration_ms,
        "explicit": int(bool(explicit)),
        "n_artists": str(artists).count(";") + 1,
        "title_len": len(track_name),
        "title_words": len(track_name.split()),
        "title_flag": int(bool(re.search(TITLE_RE, track_name, re.I))),
        "artist_fans_log": np.log1p(art.get("nb_fan", np.nan)),
        "release_year_dz": float(year.group(1)) if (year and good) else np.nan,
        "album_nb_tracks_dz": alb.get("nb_tracks", np.nan) if good else np.nan,
    })
    for t in RECORD_TYPES:
        row[f"rt_{t}"] = int(good and alb.get("record_type") == t)
    return pd.DataFrame([row]), f"Matched on Deezer: {hit['artist']['name']} - {hit['title']}"


# ------------------------------------------------------------ predictions
def predict_genre(bundle, X):
    X = X.reindex(columns=bundle["features"]).astype(float)
    p = np.zeros(len(bundle["classes"]))
    p[bundle["clf"].classes_] = bundle["clf"].predict_proba(X)[0]
    p = softmax(np.log(np.clip(p, 1e-9, 1)) / GENRE_TEMPERATURE)
    return pd.Series(p, index=bundle["classes"]).sort_values(ascending=False)


def predict_popularity(bundle, X):
    X = X.reindex(columns=bundle["features"]).astype(float)
    proba = bundle["clf"].predict_proba(X)[0]
    score = float(np.clip(bundle["reg"].predict(X)[0], 0, 100)) if "reg" in bundle else None
    return score, proba


# ------------------------------------------------------------------ charts
def genre_colors(ult):
    return {g: c for g, c in zip(sorted(ult.track_genre.unique()), px.colors.qualitative.Alphabet)}


def song_map(ult, coords_all, point, ref_genre, label):
    sample = ult.sample(min(5000, len(ult)), random_state=0)
    d = pd.DataFrame({"PC1": coords_all[sample.index, 0], "PC2": coords_all[sample.index, 1],
                      "genre": sample.track_genre.values, "popularity": sample.popularity.values,
                      "song": (sample.track_name + " - " + sample.artists).values})
    fig = px.scatter(d, x="PC1", y="PC2", color="genre", opacity=0.45,
                     hover_data={"song": True, "popularity": True, "PC1": False, "PC2": False},
                     color_discrete_map=genre_colors(ult), height=560)
    fig.update_traces(marker=dict(size=5))
    fig.add_trace(go.Scatter(x=[point[0]], y=[point[1]], mode="markers", name="This song",
                             hovertext=label, hoverinfo="text",
                             marker=dict(symbol="star", size=24, color="black",
                                         line=dict(width=2, color="white"))))
    fig.update_layout(legend_title_text="Genre", margin=dict(l=10, r=10, t=30, b=10),
                      title="Every song, positioned by its sound (2-D summary of the 132 MP3 features)")
    return fig


def popularity_hist(ult, actual, predicted):
    fig = px.histogram(ult, x="popularity", nbins=40, height=380,
                       labels={"popularity": "Popularity (0-100)"})
    fig.update_traces(marker_color="#9db4d4")
    fig.add_vline(x=actual, line_width=3, line_color="black",
                  annotation_text=f"Actual {actual:.0f}", annotation_position="top")
    if predicted is not None:
        fig.add_vline(x=predicted, line_width=3, line_dash="dash", line_color="crimson",
                      annotation_text=f"Predicted {predicted:.0f}", annotation_position="top left")
    fig.update_layout(title="Where the song sits in the popularity distribution",
                      yaxis_title="Number of songs", margin=dict(l=10, r=10, t=50, b=10))
    return fig


def popularity_box(ult, ref_genre, actual, predicted):
    order = ult.groupby("track_genre").popularity.median().sort_values().index
    fig = px.box(ult, x="track_genre", y="popularity", points=False, height=420,
                 category_orders={"track_genre": list(order)})
    fig.update_traces(marker_color="#9db4d4", line_color="#6b86ad")
    fig.add_trace(go.Scatter(x=[ref_genre], y=[actual], mode="markers", name="Actual popularity",
                             marker=dict(symbol="star", size=18, color="black")))
    if predicted is not None:
        fig.add_trace(go.Scatter(x=[ref_genre], y=[predicted], mode="markers", name="Predicted popularity",
                                 marker=dict(symbol="diamond", size=14, color="crimson")))
    fig.update_layout(title=f"Popularity by genre (song shown in '{ref_genre}')",
                      xaxis_title="", yaxis_title="Popularity", margin=dict(l=10, r=10, t=50, b=10))
    return fig


def profile_chart(ult, song, ref_genre):
    genre_mean = ult[ult.track_genre == ref_genre][PROFILE].mean()
    all_mean = ult[PROFILE].mean()
    d = pd.DataFrame({"feature": PROFILE * 3,
                      "value": list(song[PROFILE].astype(float)) + list(genre_mean) + list(all_mean),
                      "group": ["This song"] * len(PROFILE) + [f"Average {ref_genre}"] * len(PROFILE)
                               + ["Average of all songs"] * len(PROFILE)})
    fig = px.bar(d, x="feature", y="value", color="group", barmode="group", height=400,
                 color_discrete_sequence=["black", "#e07a5f", "#9db4d4"])
    fig.update_layout(title="Sound profile compared with its genre and with all songs",
                      yaxis_title="Value (0-1)", xaxis_title="", legend_title_text="",
                      margin=dict(l=10, r=10, t=50, b=10))
    return fig


def genre_overview(ult, ref_genre):
    d = ult.groupby("track_genre").agg(songs=("track_id", "size"),
                                      mean_popularity=("popularity", "mean")).reset_index()
    d["highlight"] = np.where(d.track_genre == ref_genre, "This song's genre", "Other genres")
    cmap = {"This song's genre": "crimson", "Other genres": "#9db4d4"}
    a = px.bar(d.sort_values("songs"), x="songs", y="track_genre", color="highlight", orientation="h",
               color_discrete_map=cmap, height=460, title="Songs per genre")
    b = px.bar(d.sort_values("mean_popularity"), x="mean_popularity", y="track_genre", color="highlight",
               orientation="h", color_discrete_map=cmap, height=460, title="Average popularity per genre")
    for f in (a, b):
        f.update_layout(showlegend=False, yaxis_title="", margin=dict(l=10, r=10, t=50, b=10))
    return a, b


def show_chart(container, fig):
    try:
        container.plotly_chart(fig, width="stretch")
    except TypeError:                                    # older Streamlit versions
        container.plotly_chart(fig, use_container_width=True)


def show_table(df):
    try:
        st.dataframe(df, hide_index=True, width="stretch")
    except TypeError:
        st.dataframe(df, hide_index=True, use_container_width=True)


# ---------------------------------------------------------------------- app
def main():
    st.set_page_config(page_title="Song genre and popularity", page_icon="🎵", layout="wide")
    st.title("🎵 Song genre and popularity predictor")

    missing = [p.name for p in [DATA / "dataset.csv", DATA / "ultimate_dataset.csv", GENRE_MODEL]
               if not p.exists()]
    if not any(p.exists() for p in POP_MODELS):
        missing.append("popularity_model.joblib")
    if missing:
        st.error("Missing files in " + str(DATA) + ": " + ", ".join(missing))
        st.stop()

    songs, ult = load_original(), load_ultimate()
    genre_b, pop_b = load_models()
    audio, scaler, pca, nn, coords_all = build_space()
    ult_ids = pd.Series(ult.index.values, index=ult.track_id.values)

    with st.sidebar:
        st.header("How good are the models?")
        st.markdown(
            "Measured on **artists the models had never seen**.\n\n"
            "**Genre** (14 genres, chance 7%)\n- top guess right: **58%**\n- right genre in top 3: **82%**\n\n"
            "**Popularity**\n- low / medium / high tier right: **59%** (chance 33%)\n"
            "- exact score: average error about **13 points**")
        st.caption("Only these genres can be predicted: " + ", ".join(genre_b["classes"]))

    query = st.text_input("Type a song or artist name from dataset.csv", placeholder="e.g. I'm Yours")
    if len(query.strip()) < 2:
        st.info(f"dataset.csv has {len(songs):,} songs. Type at least two letters to search.")
        return
    hits = songs[songs.search_text.str.contains(query.strip().lower(), regex=False)]
    if hits.empty:
        st.warning("No song matches that text.")
        return
    hits = hits.sort_values("popularity", ascending=False).head(50)
    labels = dict(zip(hits.track_id, hits.track_name.astype(str) + "  -  " + hits.artists.astype(str)
                      + "  (" + hits.album_name.astype(str) + ")"))
    choice = st.selectbox(f"{len(hits)} matching songs (most popular first)", list(labels), format_func=labels.get)
    song = songs[songs.track_id == choice].iloc[0]

    # ---- feature row for this song
    in_training = choice in ult_ids.index
    if in_training:
        X = ult.loc[[ult_ids[choice]]]
        note = None
    else:
        X, note = live_row(choice, song.artists, song.track_name, int(song.duration_ms), bool(song.explicit))
        if X is None:
            st.error(note)
            st.write(f"Dataset values for this song: genre **{song.dataset_genres}**, popularity **{song.popularity}**.")
            return

    # ---- predictions
    genre_p = predict_genre(genre_b, X)
    pred_genre = genre_p.index[0]
    score, tier_p = predict_popularity(pop_b, X)
    actual = float(song.popularity)
    dataset_genres = [g.strip() for g in str(song.dataset_genres).split(",")]
    ref_genre = next((g for g in dataset_genres if g in set(genre_b["classes"])), pred_genre)
    lo, hi = pop_b["cutoffs"]
    tier_names = [f"Low (up to {lo:.0f})", f"Medium ({lo:.0f}-{hi:.0f})", f"High (above {hi:.0f})"]

    st.subheader(f"{song.track_name}")
    st.caption(f"{song.artists}  |  album: {song.album_name}")
    if in_training:
        st.info("This song is part of the data the models were trained on, so its prediction is more "
                "accurate than it would be for a brand-new song.")
    else:
        st.success(note + ". This song was not in the training data, so this is a genuine out-of-sample prediction.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Predicted genre", pred_genre)
    c1.caption(f"{genre_p.iloc[0]:.0%} confident")
    c2.metric("Genre in dataset.csv", song.dataset_genres)
    if score is not None:
        c3.metric("Predicted popularity", f"{score:.0f}", f"{score - actual:+.0f} vs actual", delta_color="off")
    else:
        c3.metric("Predicted tier", tier_names[int(np.argmax(tier_p))].split(" ")[0])
    c4.metric("Actual popularity", f"{actual:.0f}", f"top {100 - (ult.popularity < actual).mean() * 100:.0f}% of songs",
              delta_color="off")

    if ref_genre in dataset_genres:
        verdict = "matches" if pred_genre in dataset_genres else "does not match"
        st.write(f"The predicted genre **{verdict}** the genre recorded in dataset.csv "
                 f"(true genre in the model's top 3: **{'yes' if set(dataset_genres) & set(genre_p.index[:3]) else 'no'}**).")
    else:
        st.write("The genre recorded in dataset.csv is not one of the 14 genres the model knows, "
                 "so the model had to choose the closest one.")

    left, right = st.columns(2)
    top5 = genre_p.head(5).iloc[::-1]
    f1 = px.bar(x=top5.values, y=top5.index, orientation="h", text=[f"{v:.0%}" for v in top5.values],
                height=300, title="Genre: five most likely")
    f1.update_layout(xaxis_title="Probability", yaxis_title="", xaxis_tickformat=".0%",
                     margin=dict(l=10, r=10, t=50, b=10))
    f1.update_traces(marker_color="#6b86ad")
    show_chart(left, f1)
    f2 = px.bar(x=tier_names, y=tier_p, text=[f"{v:.0%}" for v in tier_p], height=300,
                title="Popularity tier: chance of each")
    f2.update_layout(xaxis_title="", yaxis_title="Probability", yaxis_tickformat=".0%",
                     margin=dict(l=10, r=10, t=50, b=10))
    f2.update_traces(marker_color="#e07a5f")
    show_chart(right, f2)
    st.caption("Popularity percentages are shown as the model produces them and may be a little "
               "over-confident at the high end.")

    # ---- comparison with all songs
    st.header("Where this song stands among all songs")
    point = pca.transform(scaler.transform(X[audio]))[0]
    t1, t2, t3, t4 = st.tabs(["Song map", "Popularity", "Sound profile", "Genres overview"])

    with t1:
        show_chart(st, song_map(ult, coords_all, point, ref_genre, f"{song.track_name} - {song.artists}"))
        st.caption("Songs close together sound alike. The star is this song.")
        _, ind = nn.kneighbors(scaler.transform(X[audio]))
        near = ult.iloc[ind[0]]
        near = near[near.track_id != choice].head(8)
        st.write("**Most similar sounding songs in the data**")
        show_table(near[["track_name", "artists", "track_genre", "popularity"]].rename(columns={
            "track_name": "Song", "artists": "Artist", "track_genre": "Genre", "popularity": "Popularity"}))
    with t2:
        show_chart(st, popularity_hist(ult, actual, score))
        show_chart(st, popularity_box(ult, ref_genre, actual, score))
        same = ult[ult.track_genre == ref_genre].popularity
        st.write(f"Within **{ref_genre}** (average popularity {same.mean():.0f}), this song is more popular "
                 f"than **{(same < actual).mean():.0%}** of songs.")
    with t3:
        show_chart(st, profile_chart(ult, song, ref_genre))
    with t4:
        a, b = genre_overview(ult, ref_genre)
        ca, cb = st.columns(2)
        show_chart(ca, a)
        show_chart(cb, b)


if __name__ == "__main__":
    main()