from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
import librosa

BASE = Path(__file__).resolve().parent.parent
AUDIO = BASE / "previews"
DATA = BASE / "data"
CSV = DATA / "dataset_model.csv"
FEAT = DATA / "audio_features.csv"

def extract(tid):
    try:
        y, sr = librosa.load(AUDIO / f"{tid}.mp3", sr=22050, mono=True)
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
        row = {"track_id": tid}
        for name, m in feats.items():
            for i, v in enumerate(m):
                row[f"{name}{i}_mean"] = np.mean(v)
                row[f"{name}{i}_std"] = np.std(v)
        return row
    except Exception as e:
        print(tid, "failed:", e)

def save(rows):
    pd.DataFrame(rows).to_csv(FEAT, mode="a", index=False, header=not FEAT.exists())

def main():
    df = pd.read_csv(CSV)
    done = set(pd.read_csv(FEAT).track_id) if FEAT.exists() else set()
    todo = [t for t in df.track_id.unique()
            if t not in done and (AUDIO / f"{t}.mp3").exists()]
    rows = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for i in range(0, len(todo), 100):
            rows = [r for r in ex.map(extract, todo[i:i+100]) if r]
            if rows:
                save(rows)
            print(min(i+100, len(todo)), "/", len(todo))
    df.merge(pd.read_csv(FEAT), on="track_id").to_csv(DATA / "dataset_full.csv", index=False)

if __name__ == "__main__":
    main()