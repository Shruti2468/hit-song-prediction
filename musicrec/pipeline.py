"""Run everything: python -m musicrec.pipeline   (about 3-5 minutes on a laptop)."""
import json
import time

import joblib
import numpy as np
import pandas as pd

from . import data, embedding, genre_model, popularity_model, recommend
from .config import ART, GENRE_ORDER
from .features import GENRE_P_COLS


def main() -> None:
    ART.mkdir(exist_ok=True)
    t0 = time.time()

    print("[1/5] cleaning and splitting")
    tracks, log = data.prepare()
    data.save(tracks, log)
    tr_idx = tracks.index[tracks.split == "train"].to_numpy()
    te_idx = tracks.index[tracks.split == "test"].to_numpy()

    print("[2/5] genre classifier")
    g = genre_model.run(tracks)

    print("[3/5] popularity regressor")
    p = popularity_model.run(tracks, g["oof_proba"], g["test_proba"])

    print("[4/5] 2D map (UMAP)")
    emb = embedding.run(tracks)

    print("[5/5] recommender evaluation")
    proba = np.zeros((len(tracks), len(GENRE_ORDER)))
    proba[tr_idx], proba[te_idx] = g["oof_proba"], g["test_proba"]
    rec = recommend.evaluate(tracks, emb["scaler"], proba[te_idx].argmax(1))

    # One row per song: predictions are out-of-fold (train) or held-out (test) - never in-sample.
    pred = pd.DataFrame(proba, columns=GENRE_P_COLS)
    pred["pred_genre"] = [GENRE_ORDER[i] for i in proba.argmax(1)]
    pred["pred_genre_prob"] = proba.max(1)
    pred["pred_popularity"] = np.nan
    pred.loc[tr_idx, "pred_popularity"], pred.loc[te_idx, "pred_popularity"] = p["oof"], p["test_pred"]
    xy = np.zeros((len(tracks), 2))
    xy[tr_idx], xy[te_idx] = emb["xy_train"], emb["xy_test"]
    pred["umap_x"], pred["umap_y"] = xy[:, 0], xy[:, 1]
    pred.insert(0, "song_key", tracks.song_key.values)
    pred.to_parquet(ART / "predictions.parquet", index=False)

    joblib.dump(g["model"], ART / "genre_model.joblib")
    joblib.dump(p["model"], ART / "popularity_model.joblib")
    joblib.dump(emb["scaler"], ART / "scaler.joblib")

    metrics = {"genre": g["metrics"], "popularity": p["metrics"], "map": emb["metrics"], "recommender": rec,
               "cleaning": log}
    (ART / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"done in {time.time() - t0:.0f}s -> {ART}")


if __name__ == "__main__":
    main()
