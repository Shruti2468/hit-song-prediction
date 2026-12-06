"""Step 2: genre classifier (8 macro genres). Baselines vs LightGBM, out-of-fold predictions."""
import time

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import GENRE_ORDER, SEED
from .features import genre_codes, make_folds, model_matrix

LGBM_PARAMS = dict(
    n_estimators=300, learning_rate=0.06, num_leaves=31, min_child_samples=30,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=2.0,
    class_weight="balanced", random_state=SEED, n_jobs=2, verbose=-1,
)


def _scores(y_true, y_pred) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
    }


def run(tracks) -> dict:
    """Fit on the training artists, evaluate once on the held-out artists."""
    tr, te = tracks[tracks.split == "train"], tracks[tracks.split == "test"]
    X_tr, X_te = model_matrix(tr), model_matrix(te)
    y_tr, y_te = genre_codes(tr.macro_genre).values, genre_codes(te.macro_genre).values

    metrics = {"classes": GENRE_ORDER}

    # baseline 1: always predict the most common genre
    majority = np.bincount(y_tr).argmax()
    metrics["majority"] = _scores(y_te, np.full_like(y_te, majority))

    # baseline 2: logistic regression on the same features
    t0 = time.time()
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
    lr.fit(X_tr, y_tr)
    metrics["logreg"] = _scores(y_te, lr.predict(X_te))
    print(f"  logreg done ({time.time() - t0:.0f}s)")

    # out-of-fold probabilities for the training songs (artist-grouped folds)
    oof = np.zeros((len(tr), len(GENRE_ORDER)))
    for k, (a, b) in enumerate(make_folds(tr)):
        m = LGBMClassifier(**LGBM_PARAMS).fit(X_tr.iloc[a], y_tr[a])
        oof[b] = m.predict_proba(X_tr.iloc[b])
        print(f"  genre fold {k + 1}/5 done ({time.time() - t0:.0f}s)")
    metrics["lgbm_cv"] = _scores(y_tr, oof.argmax(1))

    # final model on all training songs, scored on the unseen test artists
    final = LGBMClassifier(**LGBM_PARAMS).fit(X_tr, y_tr)
    p_te = final.predict_proba(X_te)
    pred = p_te.argmax(1)
    metrics["lgbm"] = _scores(y_te, pred)
    amb = ~te.genre_ambiguous.values
    metrics["lgbm_unambiguous"] = _scores(y_te[amb], pred[amb])

    rep = classification_report(y_te, pred, target_names=GENRE_ORDER, output_dict=True, zero_division=0)
    metrics["per_class"] = {g: {k: float(rep[g][k]) for k in ("precision", "recall", "f1-score", "support")}
                            for g in GENRE_ORDER}
    metrics["confusion"] = confusion_matrix(y_te, pred, normalize="true").round(4).tolist()
    return {"model": final, "oof_proba": oof, "test_proba": p_te, "metrics": metrics}
