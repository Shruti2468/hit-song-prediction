"""Step 3: popularity regression (0-100) with a feature-group ablation."""
import numpy as np
import lightgbm as lgb
from lightgbm import LGBMRegressor
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import SEED
from .features import make_folds, model_matrix

REG_PARAMS = dict(
    learning_rate=0.03, num_leaves=31, min_child_samples=50, subsample=0.8, subsample_freq=1,
    colsample_bytree=0.8, reg_lambda=5.0, random_state=SEED, n_jobs=2, verbose=-1,
)


def _scores(y, p) -> dict:
    return {
        "mae": float(mean_absolute_error(y, p)),
        "rmse": float(np.sqrt(mean_squared_error(y, p))),
        "r2": float(r2_score(y, p)),
        "spearman": float(spearmanr(y, p)[0]),
    }


def _best_n_trees(X, y, groups) -> int:
    """Early stopping on an artist-grouped validation carve-out of the training data."""
    a, b = next(GroupShuffleSplit(1, test_size=0.15, random_state=SEED).split(X, groups=groups))
    m = LGBMRegressor(n_estimators=2000, **REG_PARAMS)
    m.fit(X.iloc[a], y[a], eval_set=[(X.iloc[b], y[b])], callbacks=[lgb.early_stopping(60, verbose=False)])
    return max(int(m.best_iteration_), 50)


def contributions(model, X) -> tuple[np.ndarray, float]:
    """Per-feature SHAP-style contributions from LightGBM itself (no extra library)."""
    c = model.booster_.predict(X, pred_contrib=True)
    return c[:, :-1], float(c[0, -1])


def run(tracks, genre_oof, genre_test) -> dict:
    tr, te = tracks[tracks.split == "train"], tracks[tracks.split == "test"]
    y_tr, y_te = tr.popularity.values.astype(float), te.popularity.values.astype(float)
    groups = tr.primary_artist.values

    Xa_tr, Xa_te = model_matrix(tr), model_matrix(te)                         # audio + basic
    Xg_tr, Xg_te = model_matrix(tr, genre_oof), model_matrix(te, genre_test)  # + predicted genre

    ablation = {"Predict the training mean": _scores(y_te, np.full_like(y_te, y_tr.mean()))}
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=10)).fit(Xa_tr, y_tr)
    ablation["Linear model, audio features"] = _scores(y_te, ridge.predict(Xa_te))

    n_a = _best_n_trees(Xa_tr, y_tr, groups)
    m_a = LGBMRegressor(n_estimators=n_a, **REG_PARAMS).fit(Xa_tr, y_tr)
    ablation["LightGBM, audio features"] = _scores(y_te, m_a.predict(Xa_te))

    n_g = _best_n_trees(Xg_tr, y_tr, groups)
    final = LGBMRegressor(n_estimators=n_g, **REG_PARAMS).fit(Xg_tr, y_tr)
    p_te = np.clip(final.predict(Xg_te), 0, 100)
    ablation["LightGBM, audio + predicted genre"] = _scores(y_te, p_te)

    # out-of-fold predictions for the training songs (what the app shows for them)
    oof = np.zeros(len(tr))
    for a, b in make_folds(tr):
        m = LGBMRegressor(n_estimators=n_g, **REG_PARAMS).fit(Xg_tr.iloc[a], y_tr[a])
        oof[b] = m.predict(Xg_tr.iloc[b])
    oof = np.clip(oof, 0, 100)

    nz = y_te > 0
    sample = np.random.default_rng(SEED).choice(len(Xg_te), size=min(2000, len(Xg_te)), replace=False)
    contrib, _ = contributions(final, Xg_te.iloc[sample])
    importance = dict(zip(Xg_te.columns, np.abs(contrib).mean(0).round(4)))

    metrics = {
        "ablation": ablation,
        "final": ablation["LightGBM, audio + predicted genre"],
        "final_nonzero": _scores(y_te[nz], p_te[nz]),
        "n_trees": {"audio": n_a, "audio_genre": n_g},
        "importance": {k: float(v) for k, v in importance.items()},
        "test_mean": float(y_te.mean()), "test_std": float(y_te.std()),
    }
    return {"model": final, "oof": oof, "test_pred": p_te, "metrics": metrics}
