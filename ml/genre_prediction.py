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
from scipy.special import softmax

D = Path(r"C:\Users\shruti suresh\OneDrive\Desktop\Data mining\fourth\data")
MODEL = "genre_predictor.joblib"
API = "https://api.deezer.com"
RECORD_TYPES = ["album", "single", "ep", "compile"]
DEEZER_COLS = (["duration_ms", "explicit", "artist_fans_log", "release_year_dz",
                "album_nb_tracks_dz"] + [f"rt_{t}" for t in RECORD_TYPES])

# Strongly regularized LightGBM settings (best in cross-validation on unseen artists).
PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=15, subsample=0.7,
              subsample_freq=1, colsample_bytree=0.4, reg_lambda=10.0,
              min_child_samples=60, n_jobs=-1, verbose=-1, random_state=0)

# Temperature scaling fitted on cross-validated predictions: makes the percentages honest
# (a displayed 90% is right about 90% of the time). Does not change the ranking.
TEMPERATURE = 1.15


# ----------------------------------------------------------------- training
def train():
    df = pd.read_csv(D / "ultimate_dataset.csv")
    df = df[(df.tempo > 0) & (df.time_signature > 0)].reset_index(drop=True)
    df["explicit"] = df.explicit.astype(int)

    good = (df.deezer_found == 1) & (df.duration_gap_s < 10)   # Deezer match is the same version
    df["artist_fans_log"] = np.log1p(df.artist_fans)
    df["release_year_dz"] = df.release_year.where(good)
    df["album_nb_tracks_dz"] = df.album_nb_tracks.where(good)
    rtype = df.record_type.where(good)
    for t in RECORD_TYPES:
        df[f"rt_{t}"] = (rtype == t).astype(int)

    audio = [c for c in df.columns if c.endswith(("_mean", "_std"))]
    features = audio + DEEZER_COLS
    classes = np.array(sorted(df.track_genre.unique()))
    y = pd.Categorical(df.track_genre, categories=classes).codes

    model = LGBMClassifier(**PARAMS).fit(df[features], y)
    joblib.dump({"clf": model, "features": features, "classes": classes}, D / MODEL)
    print(f"Trained on {len(df)} songs, {len(classes)} genres, {len(features)} features.")
    print("Saved", D / MODEL)


# --------------------------------------------------------------- prediction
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
        "artist_fans_log": np.log1p(art.get("nb_fan", np.nan)),
        "release_year_dz": float(year.group(1)) if year else np.nan,
        "album_nb_tracks_dz": alb.get("nb_tracks", np.nan),
    })
    for t in RECORD_TYPES:
        row[f"rt_{t}"] = int(alb.get("record_type") == t)

    X = pd.DataFrame([row]).reindex(columns=bundle["features"])
    p = np.zeros(len(bundle["classes"]))
    p[bundle["clf"].classes_] = bundle["clf"].predict_proba(X)[0]
    p = softmax(np.log(np.clip(p, 1e-9, 1)) / TEMPERATURE)       # calibrated percentages

    print("\nMost likely genres:")
    for j in np.argsort(p)[::-1][:3]:
        print(f"  {bundle['classes'][j]:15s} {p[j]:.0%}")
    print("Only these genres are possible: " + ", ".join(bundle["classes"]))


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "predict":
        predict(sys.argv[2], sys.argv[3])
    else:
        train()