"""Step 5: content-based recommender (cosine similarity + soft genre boost + artist cap)."""
import numpy as np
import pandas as pd

from .config import GENRE_ORDER, SEED, SIM_FEATURES
from .features import genre_codes, sim_matrix


class Recommender:
    """Recommends songs from a pool (the training catalogue)."""

    def __init__(self, pool: pd.DataFrame, scaler):
        self.pool = pool.reset_index(drop=True)
        self.scaler = scaler
        self.Z = scaler.transform(sim_matrix(self.pool)).astype(np.float32)
        norm = np.linalg.norm(self.Z, axis=1, keepdims=True)
        self.Zn = self.Z / np.maximum(norm, 1e-9)
        self.genre = genre_codes(self.pool.macro_genre).values
        self.artist = self.pool.primary_artist.values
        self.keys = self.pool.song_key.values

    def scale(self, features: pd.DataFrame) -> np.ndarray:
        return self.scaler.transform(sim_matrix(features)).astype(np.float32)

    def recommend_z(self, z, pred_genre: int | None, k=10, genre_weight=0.1,
                    exclude_key=None, max_per_artist=2):
        """Return (pool row indices, cosine similarities) for one scaled query vector."""
        zn = z / max(float(np.linalg.norm(z)), 1e-9)
        sim = self.Zn @ zn
        score = sim.copy()
        if pred_genre is not None and genre_weight > 0:
            score += genre_weight * (self.genre == pred_genre)
        if exclude_key is not None:
            score[self.keys == exclude_key] = -np.inf
        cand = np.argpartition(-score, 200)[:200]
        cand = cand[np.argsort(-score[cand])]
        picked, per_artist = [], {}
        for i in cand:
            a = self.artist[i]
            if per_artist.get(a, 0) >= max_per_artist:
                continue
            per_artist[a] = per_artist.get(a, 0) + 1
            picked.append(i)
            if len(picked) == k:
                break
        idx = np.array(picked)
        return idx, sim[idx]

    def recommend(self, features_row: pd.DataFrame, pred_genre, **kw) -> pd.DataFrame:
        z = self.scale(features_row)[0]
        idx, sim = self.recommend_z(z, pred_genre, **kw)
        out = self.pool.iloc[idx].copy()
        out["similarity"] = sim
        return out

    def closest_features(self, z_query, idx, n=2) -> list[str]:
        """Names of the n features on which the recommended song is closest to the query."""
        d = np.abs(self.Z[idx] - z_query)
        return [", ".join(np.array(SIM_FEATURES)[np.argsort(row)[:n]]) for row in d]


def evaluate(tracks, scaler, test_pred_genre, lambdas=(0, 0.05, 0.1, 0.2, 0.3, 0.5),
             n_queries=1500, k=10) -> dict:
    """Offline check: do the top-k recommendations for UNSEEN songs share the query's true genre?"""
    pool = tracks[tracks.split == "train"]
    te = tracks[tracks.split == "test"].reset_index(drop=True)
    rec = Recommender(pool, scaler)
    q = np.random.default_rng(SEED).choice(len(te), size=min(n_queries, len(te)), replace=False)
    Zq = rec.scale(te.iloc[q])
    true_g = genre_codes(te.macro_genre).values[q]
    pred_g = np.asarray(test_pred_genre)[q]
    share = np.bincount(rec.genre, minlength=len(GENRE_ORDER)) / len(rec.genre)
    pop = rec.pool.popularity.values

    rows = []
    for lam in lambdas:
        hit, sims, arts, pops = [], [], [], []
        for z, tg, pg in zip(Zq, true_g, pred_g):
            idx, s = rec.recommend_z(z, int(pg), k=k, genre_weight=lam)
            hit.append((rec.genre[idx] == tg).mean())
            sims.append(s.mean())
            arts.append(len(set(rec.artist[idx])))
            pops.append(pop[idx].mean())
        rows.append({"genre_weight": lam, "hit_at_10": float(np.mean(hit)), "mean_similarity": float(np.mean(sims)),
                     "unique_artists": float(np.mean(arts)), "mean_popularity": float(np.mean(pops))})
    return {"random_hit_at_10": float(share[true_g].mean()), "by_genre_weight": rows,
            "n_queries": int(len(q)), "pool_size": int(len(rec.pool))}
