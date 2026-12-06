# Music Explorer

Music Explorer is a Spotify tracks data-mining project. It cleans the source catalogue, trains genre and popularity models, evaluates a content-based recommender, and presents the data and results in a Streamlit dashboard.

## Project layout

```text
.
├── app/
│   ├── streamlit_app.py
│   ├── ui.py
│   ├── spotify.py
│   └── views/
│       ├── explorer.py
│       ├── analysis.py
│       └── models.py
├── artifacts/
├── data/
│   └── dataset.csv
├── musicrec/
│   ├── __init__.py
│   ├── config.py
│   ├── data.py
│   ├── embedding.py
│   ├── features.py
│   ├── genre_model.py
│   ├── pipeline.py
│   ├── popularity_model.py
│   └── recommend.py
├── requirements.txt
└── README.md
```

### Source files

#### `musicrec/` — data preparation, models, and recommendations

- **`__init__.py`** — marks `musicrec` as a Python package so it can be run with `python -m musicrec.pipeline`.
- **`config.py`** — defines project paths, the random seed and artist-level test split, model and similarity features, the mapping from raw genres to eight macro-genres, and chart colors.
- **`data.py`** — reads and cleans the input CSV, maps genres, removes invalid rows, deduplicates tracks, creates a primary-artist train/test split, and saves the cleaned tracks and cleaning log.
- **`features.py`** — builds model and similarity feature matrices, maps genre names to numeric codes, and creates stratified cross-validation folds grouped by artist.
- **`genre_model.py`** — compares a majority-class baseline and logistic regression with a LightGBM genre classifier. Produces cross-validated training predictions and held-out test predictions and metrics.
- **`popularity_model.py`** — compares a mean baseline, Ridge regression, and LightGBM regressors. Evaluates audio-only features against audio plus predicted genre probabilities; also calculates per-feature LightGBM contributions.
- **`embedding.py`** — standardizes continuous audio features, fits a two-dimensional UMAP map on training songs, places test songs onto that fitted map, and compares 15-nearest-neighbor genre accuracy in 2D and the full standardized feature space.
- **`recommend.py`** — recommends songs from the training catalogue using cosine similarity over standardized audio features, an optional predicted-genre score boost, and a limit of two recommendations per artist. Includes offline hit@10 evaluation.
- **`pipeline.py`** — runs the full sequence: data cleaning, genre model, popularity model, UMAP map, recommender evaluation, and saving of prediction tables, models, and metrics.

#### `app/` — Streamlit dashboard

- **`streamlit_app.py`** — Streamlit entry point and navigation for the dashboard's three pages.
- **`ui.py`** — shared artifact loaders, caches, theme-aware chart helpers, genre profiles, map sampling, and map placement for user-supplied audio profiles.
- **`spotify.py`** — creates Spotify embed/open links. Album, release-date, current-popularity, and cover-image metadata can optionally be fetched using Spotify Web API credentials.
- **`views/explorer.py`** — lets users search tracks, inspect genre/popularity predictions and audio profiles, play tracks, get recommendations, and submit a custom audio-feature profile.
- **`views/analysis.py`** — displays the cleaning funnel, dataset and genre counts, popularity by genre, audio-feature distributions and correlations, and average genre audio profiles.
- **`views/models.py`** — displays classifier and regressor comparisons, per-genre classifier results, the UMAP map, popularity feature contributions, and recommender evaluation.

#### Data, generated artifacts, and dependencies

- **`data/dataset.csv`** — input Spotify Tracks Dataset CSV. This file must be present before running the training pipeline.
- **`artifacts/tracks.parquet`** — cleaned, deduplicated track table, including the artist-based split and genre labels.
- **`artifacts/cleaning_log.json`** — counts recorded at each cleaning stage.
- **`artifacts/predictions.parquet`** — one row per cleaned song with genre probabilities, predicted genre and popularity, and UMAP coordinates. Training rows use out-of-fold predictions; test rows use held-out predictions.
- **`artifacts/genre_model.joblib`** — fitted LightGBM genre classifier.
- **`artifacts/popularity_model.joblib`** — fitted LightGBM popularity regressor.
- **`artifacts/scaler.joblib`** — fitted feature scaler used by the UMAP/recommender feature workflow.
- **`artifacts/metrics.json`** — evaluation metrics for cleaning, genre classification, popularity regression, UMAP, and recommendations.
- **`requirements.txt`** — Python dependencies. `umap-learn` is needed to rerun model training; `requests` is only used for optional Spotify API metadata.

The `.venv` and `__pycache__` directories, if present, are local Python environment and bytecode files; they are not project source or required outputs.

## Data preparation and analysis

The input is the 114,000-row Spotify Tracks Dataset with 114 raw genre labels. The preparation pipeline:

1. Removes rows without an artist or track title.
2. Removes invalid audio-analysis rows (nonpositive tempo or time signature, or tracks shorter than 30 seconds).
3. Groups the retained genre labels into eight macro-genres and excludes 22 labels that represent moods, occasions, kids/comedy, or country-name categories.
4. Identifies duplicates using normalized artist and track title. When multiple versions exist, it keeps the most popular version, assigns the most frequent macro-genre, and flags tracks that appeared in more than one macro-genre.
5. Adds duration in minutes, a numeric explicit flag, and the primary artist.
6. Splits by primary artist, holding out 10% of artists for testing so the same primary artist does not occur in both train and test data.

The generated cleaning log currently records **65,643 unique songs** from **14,302 artists**: **59,068 training songs** and **6,575 held-out songs**. About **6.4%** of songs have ambiguous macro-genre labels, and about **5.8%** have popularity zero. These counts describe the artifacts currently in this project; they can change if the input dataset changes.

The analysis page explores genre balance, popularity distributions, audio-feature distributions, feature/popularity correlations, and average feature profiles by genre. The source dataset samples raw genres evenly, so cleaned genre counts should not be interpreted as real-world genre prevalence. Popularity also depends on factors not represented by audio features—such as artist reach, marketing, and playlists—so audio-only popularity estimates have important limits.

## Models and evaluation

All reported model test metrics use songs from held-out artists. The training-side predictions displayed in the explorer are out-of-fold rather than predictions from a model fitted on those same rows.

### Genre classification

The target is one of eight macro-genres. Features include nine audio characteristics (danceability, energy, loudness, speechiness, acousticness, instrumentalness, liveness, valence, and tempo), plus duration, explicitness, mode, key, and time signature.

The project compares a most-common-genre baseline, balanced logistic regression, and a class-balanced LightGBM classifier. LightGBM uses five stratified folds grouped by artist for out-of-fold probabilities, then a final fit on the full training split. Evaluation includes accuracy, macro-F1, per-class precision/recall/F1, and a normalized confusion matrix; it also reports results for test songs with unambiguous genre labels.

In the current `metrics.json`, the held-out LightGBM result is **57.1% accuracy** and **0.474 macro-F1**, compared with **23.7% accuracy** for the majority-class baseline. Results vary substantially by class: the current test F1 is strongest for Classical & Ambient and Electronic, while Hip-Hop & R&B is difficult and has relatively few test examples.

### Popularity regression

Popularity is predicted on its dataset scale of 0–100. The feature comparison includes the training-set mean, Ridge regression using audio features, LightGBM using audio features, and LightGBM using audio plus out-of-fold/test genre probabilities. Artist-grouped validation and early stopping select the LightGBM tree count. The project reports MAE, RMSE, R², and Spearman correlation, plus a separate evaluation excluding popularity-zero songs.

The current held-out audio-plus-genre LightGBM result is **14.1 MAE points**, **17.9 RMSE points**, **0.168 R²**, and **0.425 Spearman correlation**. Adding predicted genre probabilities changes the audio-only MAE only slightly (14.18 to 14.12), so popularity remains a relatively hard target using these features alone. Feature contributions are computed with LightGBM's built-in contribution output; they describe this fitted model and are not causal effects.

### UMAP map and recommender

The map uses the nine audio features plus duration, standardized using training songs. UMAP is fitted on training songs only; held-out songs are transformed onto that map. A 15-neighbor genre check scores **46.7% accuracy in 2D**, compared with **57.7% using the full standardized feature space**, indicating that the map is a visualization and loses some predictive structure.

The recommender searches the training catalogue using cosine similarity in the same 10-dimensional standardized audio-feature space. It can add a small score bonus for the predicted genre and returns at most two songs per artist. Offline evaluation queries up to 1,500 held-out songs, measuring genre hit@10, mean similarity, artist diversity, and mean popularity. In the current run, hit@10 is **43.9% with no genre boost** and **55.2% with the dashboard's default 0.05 boost**, compared with **17.7%** for the random-genre baseline. Hit@10 measures genre agreement, not whether a listener personally likes a recommendation.

## Setup and usage

Run commands from the project root (the directory containing `musicrec/` and `app/`). Provide the Spotify Tracks Dataset CSV at `data/dataset.csv`.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m musicrec.pipeline
python -m streamlit run app/streamlit_app.py
```

The pipeline recreates the files in `artifacts/`. The dashboard expects these generated artifacts and reports an error if predictions are missing. Spotify playback embeds and track links do not need API credentials. To enable the optional Web API metadata, set `SPOTIFY_CLIENT_ID` and `SPOTIFY_CLIENT_SECRET` in the environment before launching Streamlit.
