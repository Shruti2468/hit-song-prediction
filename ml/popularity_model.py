"""Popularity tier model: predicts the chance a song is LOW / MEDIUM / HIGH popularity.
(MP3 preview features + Deezer metadata; no genre, no Spotify audio columns, no dataset counts.)

Train / evaluate:   python popularity_tiers.py
Predict a new song: python popularity_tiers.py predict "Artist" "Track title"

Needs: pip install pandas numpy scikit-learn lightgbm librosa requests joblib
Run deezer_meta.py and the ultimate_dataset step first (ultimate_dataset.csv must exist).
"""
import re
import sys
import tempfile
from difflib import SequenceMatcher
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from sklearn.model_selection import GroupKFold, cross_val_predict

D = Path(r"C:\Users\shruti suresh\OneDrive\Desktop\Data mining\fourth\data")
MODEL = "popularity_tier_model.joblib"
API = "https://api.deezer.com"
RECORD_TYPES = ["album", "single", "ep", "compile"]
TITLE_RE = r"remix|live|acoustic|version|feat|remaster|edit|cover"
PARAMS = dict(n_estimators=600, learning_rate=0.03, num_leaves=31, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.6, reg_lambda=1.0,
              min_child_samples=20, n_jobs=-1, verbose=-1, random_state=0)
CORE = (["duration_ms", "explicit", "n_artists", "title_len", "title_words", "title_flag",
         "artist_fans_log", "release_year_dz", "album_nb_tracks_dz"]
        + [f"rt_{t}" for t in RECORD_TYPES])


def tier_of(pop, cutoffs):
    """0 = low, 1 = medium, 2 = high (equal thirds of the training data)."""
    return np.searchsorted(cutoffs, pop, side="left")


# ------------------------------------------------------------------ training
def build_training_frame():
    df = pd.read_csv(D / "ultimate_dataset.csv")
    df = df[(df.tempo > 0) & (df.time_signature > 0)].reset_index(drop=True)
    df["explicit"] = df.explicit.astype(int)
    df["n_artists"] = df.artists.str.count(";") + 1
    df["title_len"] = df.track_name.str.len()
    df["title_words"] = df.track_name.str.split().str.len()
    df["title_flag"] = df.track_name.str.contains(TITLE_RE, case=False).astype(int)

    good = (df.deezer_found == 1) & (df.duration_gap_s < 10)   # Deezer match is the same version
    df["artist_fans_log"] = np.log1p(df.artist_fans)
    df["release_year_dz"] = df.release_year.where(good)
    df["album_nb_tracks_dz"] = df.album_nb_tracks.where(good)
    rtype = df.record_type.where(good)
    rt = pd.DataFrame({f"rt_{t}": (rtype == t).astype(int) for t in RECORD_TYPES})
    return pd.concat([df, rt], axis=1)


def train():
    df = build_training_frame()
    audio = [c for c in df.columns if c.endswith(("_mean", "_std"))]
    features = CORE + audio
    X, y = df[features], df.popularity
    groups = df.artists.str.split(";").str[0]          # an artist is never in train and test
    cutoffs = y.quantile([1 / 3, 2 / 3]).values
    tier = tier_of(y, cutoffs)

    print(f"{len(df)} songs, {len(audio)} MP3 features, {len(features)} features in total")
    print("Tier cutoffs (popularity):", cutoffs.round(1).tolist())

    proba = cross_val_predict(LGBMClassifier(**PARAMS), X, tier, cv=GroupKFold(5),
                              groups=groups, method="predict_proba")
    pc = proba.argmax(axis=1)
    print("\nCross-validated on unseen artists:")
    print(f"  Tiers: Acc={accuracy_score(tier, pc):.3f}  F1={f1_score(tier, pc, average='macro'):.3f}  "
          f"QWK={cohen_kappa_score(tier, pc, weights='quadratic'):.3f}  (chance acc 0.333)")

    # Calibration: when the model says "X% sure", how often is it right?
    conf = proba.max(axis=1)
    hit = (pc == tier).astype(float)
    bins = pd.cut(conf, [0, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0])
    cal = (pd.DataFrame({"bin": bins, "conf": conf, "hit": hit})
           .groupby("bin", observed=True)
           .agg(songs=("hit", "size"), stated_confidence=("conf", "mean"), actually_right=("hit", "mean")))
    print("\nCalibration of the predicted tier (cross-validated):")
    print(cal.round(3).to_string())

    p_high = proba[:, 2]
    hb = pd.cut(p_high, [0, 0.2, 0.4, 0.6, 0.8, 1.0], include_lowest=True)
    hc = (pd.DataFrame({"bin": hb, "p": p_high, "is_high": (tier == 2).astype(float)})
          .groupby("bin", observed=True)
          .agg(songs=("p", "size"), predicted_P_high=("p", "mean"), actually_high=("is_high", "mean")))
    print("\nCalibration of P(high):")
    print(hc.round(3).to_string())

    clf = LGBMClassifier(**PARAMS).fit(X, tier)
    joblib.dump({"clf": clf, "features": features, "cutoffs": cutoffs}, D / MODEL)
    print("\nSaved", D / MODEL)


# ---------------------------------------------------------------- prediction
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


def predict(artist, title):
    bundle = joblib.load(D / MODEL)
    hit = find_track(artist, title)
    if not hit:
        sys.exit("No matching Deezer track with a preview was found.")
    art = deezer_get(f"artist/{hit['artist']['id']}") or {}
    alb = deezer_get(f"album/{hit['album']['id']}") or {}
    print(f"Matched: {hit['artist']['name']} - {hit['title']} (album: {hit['album']['title']})")

    with tempfile.TemporaryDirectory() as tmp:
        mp3 = Path(tmp) / "preview.mp3"
        mp3.write_bytes(requests.get(hit["preview"], timeout=30).content)
        row = mp3_features(str(mp3))

    year = re.search(r"(\d{4})", str(alb.get("release_date", "")))
    row.update({
        "duration_ms": hit["duration"] * 1000,
        "explicit": int(bool(hit.get("explicit_lyrics"))),
        "n_artists": 1,
        "title_len": len(hit["title"]),
        "title_words": len(hit["title"].split()),
        "title_flag": int(bool(re.search(TITLE_RE, hit["title"], re.I))),
        "artist_fans_log": np.log1p(art.get("nb_fan", np.nan)),
        "release_year_dz": float(year.group(1)) if year else np.nan,
        "album_nb_tracks_dz": alb.get("nb_tracks", np.nan),
    })
    for t in RECORD_TYPES:
        row[f"rt_{t}"] = int(alb.get("record_type") == t)

    X = pd.DataFrame([row]).reindex(columns=bundle["features"])
    proba = bundle["clf"].predict_proba(X)[0]
    lo, hi = bundle["cutoffs"]
    print("\nChance of each popularity tier:")
    for name, p in zip([f"low (<= {lo:.0f})", f"medium ({lo:.0f}-{hi:.0f})", f"high (> {hi:.0f})"], proba):
        print(f"  {name:18s} {p:.0%}")
    print("Note: strong percentages run about 5-10 points high (see calibration table from training).")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "predict":
        predict(sys.argv[2], sys.argv[3])
    else:
        train()