"""Shared helpers: feature matrices, genre codes, cross-validation folds."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .config import GENRE_ORDER, MODEL_FEATURES, SIM_FEATURES, SEED

GENRE_TO_CODE = {g: i for i, g in enumerate(GENRE_ORDER)}
# LightGBM rejects commas in feature names, so genre-probability columns get neutral names.
GENRE_P_COLS = [f"genre_p_{i}" for i in range(len(GENRE_ORDER))]


def pretty_feature(name: str) -> str:
    """Human-readable feature name for charts."""
    if name.startswith("genre_p_"):
        return f"P({GENRE_ORDER[int(name.split('_')[-1])]})"
    return {"duration_min": "duration", "time_signature": "time signature"}.get(name, name)


def genre_codes(s: pd.Series) -> pd.Series:
    return s.map(GENRE_TO_CODE).astype(int)


def model_matrix(df: pd.DataFrame, genre_proba: np.ndarray | None = None) -> pd.DataFrame:
    """Feature matrix for the models; optionally append predicted genre probabilities."""
    X = df[MODEL_FEATURES].astype(float).reset_index(drop=True)
    if genre_proba is not None:
        P = pd.DataFrame(genre_proba, columns=GENRE_P_COLS)
        X = pd.concat([X, P], axis=1)
    return X


def sim_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Continuous features used for the 2D map and the recommender (as a DataFrame, so scaler sees names)."""
    return df[SIM_FEATURES].astype(float).reset_index(drop=True)


def make_folds(train: pd.DataFrame, n_splits: int = 5):
    """Grouped by artist (no artist in two folds), stratified by genre. Same folds everywhere."""
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    return list(sgkf.split(train, genre_codes(train.macro_genre), groups=train.primary_artist))
