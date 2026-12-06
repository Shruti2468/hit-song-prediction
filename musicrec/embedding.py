"""Step 4: 2D map of the song space (UMAP), fitted on training songs only."""
import numpy as np
import umap
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from .config import SEED
from .features import genre_codes, sim_matrix


def run(tracks) -> dict:
    tr, te = tracks[tracks.split == "train"], tracks[tracks.split == "test"]
    scaler = StandardScaler().fit(sim_matrix(tr))
    Z_tr, Z_te = scaler.transform(sim_matrix(tr)), scaler.transform(sim_matrix(te))

    reducer = umap.UMAP(n_neighbors=30, min_dist=0.25, n_components=2, random_state=SEED)
    xy_tr = reducer.fit_transform(Z_tr)
    xy_te = reducer.transform(Z_te)           # unseen songs are PLACED on the fitted map

    y_tr, y_te = genre_codes(tr.macro_genre).values, genre_codes(te.macro_genre).values
    knn_2d = KNeighborsClassifier(15).fit(xy_tr, y_tr).score(xy_te, y_te)
    knn_full = KNeighborsClassifier(15).fit(Z_tr, y_tr).score(Z_te, y_te)

    return {
        "scaler": scaler, "xy_train": xy_tr, "xy_test": xy_te,
        "metrics": {"knn_accuracy_2d": float(knn_2d), "knn_accuracy_full": float(knn_full)},
    }
