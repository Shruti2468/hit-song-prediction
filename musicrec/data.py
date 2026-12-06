"""Step 1: clean the raw Spotify tracks CSV, map genres, de-duplicate, split by artist."""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from .config import ART, DATA_PATH, RAW_TO_MACRO, SEED, TEST_FRAC


def _norm(s: pd.Series) -> pd.Series:
    return s.fillna("").str.lower().str.strip()


def prepare(path=DATA_PATH) -> tuple[pd.DataFrame, dict]:
    """Return (tracks, log). One row per unique song, with a train/test `split` column."""
    raw = pd.read_csv(path)
    log = {"steps": [], "raw_genres": int(raw.track_genre.nunique())}

    def step(name: str, n_rows: int):
        log["steps"].append({"step": name, "rows": int(n_rows)})

    step("Raw rows in CSV", len(raw))

    df = raw.drop(columns=[c for c in raw.columns if c.startswith("Unnamed")]).copy()
    df = df.dropna(subset=["artists", "track_name"])
    step("Drop rows with missing artist or title", len(df))

    bad = (df.tempo <= 0) | (df.time_signature <= 0) | (df.duration_ms < 30_000)
    df = df[~bad]
    step("Drop broken audio analysis (tempo 0, time signature 0, shorter than 30 s)", len(df))

    df["macro_genre"] = df.track_genre.map(RAW_TO_MACRO)
    df = df.dropna(subset=["macro_genre"])
    step("Drop mood, occasion, kids and country-label genres (22 of 114)", len(df))

    # ---- de-duplicate: same song appears under several genres and as single + album ----
    df["song_key"] = _norm(df.artists) + "||" + _norm(df.track_name)
    counts = df.groupby(["song_key", "macro_genre"]).size().rename("n").reset_index()
    n_macro = counts.groupby("song_key").macro_genre.nunique().rename("n_macro")
    top_genre = counts.sort_values("n", ascending=False).drop_duplicates("song_key")[["song_key", "macro_genre"]]
    raw_genres = df.groupby("song_key").track_genre.agg(lambda s: "|".join(sorted(set(s)))).rename("raw_genres")

    df = df.sort_values("popularity", ascending=False)       # keep the most popular version
    first = df.drop_duplicates("song_key").drop(columns=["macro_genre", "track_genre"])
    tracks = (first.merge(top_genre, on="song_key")
                   .merge(n_macro, on="song_key")
                   .merge(raw_genres, on="song_key"))
    tracks["genre_ambiguous"] = tracks.n_macro > 1
    tracks = tracks.drop(columns="n_macro")
    step("Unique songs (artist + title), most popular version kept", len(tracks))

    # ---- model features ----
    tracks["duration_min"] = (tracks.duration_ms / 60_000).clip(0.5, 10)
    tracks["explicit"] = tracks.explicit.astype(int)
    tracks["primary_artist"] = tracks.artists.str.split(";").str[0].str.strip()

    # ---- split by ARTIST so no artist appears on both sides (prevents leakage) ----
    gss = GroupShuffleSplit(n_splits=1, test_size=TEST_FRAC, random_state=SEED)
    train_idx, test_idx = next(gss.split(tracks, groups=tracks.primary_artist))
    tracks["split"] = "train"
    tracks.iloc[test_idx, tracks.columns.get_loc("split")] = "test"
    assert not set(tracks.loc[tracks.split == "train", "primary_artist"]) & \
               set(tracks.loc[tracks.split == "test", "primary_artist"])

    tracks = tracks.reset_index(drop=True)
    log.update(
        n_tracks=int(len(tracks)),
        n_artists=int(tracks.primary_artist.nunique()),
        n_train=int((tracks.split == "train").sum()),
        n_test=int((tracks.split == "test").sum()),
        popularity_zero_share=float((tracks.popularity == 0).mean()),
        ambiguous_share=float(tracks.genre_ambiguous.mean()),
    )
    return tracks, log


def save(tracks: pd.DataFrame, log: dict) -> None:
    ART.mkdir(exist_ok=True)
    tracks.to_parquet(ART / "tracks.parquet", index=False)
    (ART / "cleaning_log.json").write_text(json.dumps(log, indent=2))


def load_tracks() -> pd.DataFrame:
    return pd.read_parquet(ART / "tracks.parquet")


if __name__ == "__main__":
    t, lg = prepare()
    save(t, lg)
    print(json.dumps(lg, indent=2))
    print(t.macro_genre.value_counts())
