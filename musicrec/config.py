"""Central configuration: paths, feature lists, genre mapping, colors."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "dataset.csv"
ART = ROOT / "artifacts"

SEED = 42
TEST_FRAC = 0.10          # share of ARTISTS held out as the "unseen songs" test set

# --- features -----------------------------------------------------------------
AUDIO_FEATURES = [
    "danceability", "energy", "loudness", "speechiness", "acousticness",
    "instrumentalness", "liveness", "valence", "tempo",
]
# everything the classifiers / regressors see
MODEL_FEATURES = AUDIO_FEATURES + ["duration_min", "explicit", "mode", "key", "time_signature"]
# used for the 2D map and the recommender (continuous, comparable features)
SIM_FEATURES = AUDIO_FEATURES + ["duration_min"]

# --- 114 raw genres -> 8 macro genres ------------------------------------------
# 8 classes on purpose: the dashboard palette has 8 distinguishable hues.
GENRE_MAP = {
    "Pop": [
        "pop", "indie-pop", "j-pop", "k-pop", "cantopop", "mandopop", "j-idol", "synth-pop",
    ],
    "Rock & Metal": [
        "rock", "alt-rock", "alternative", "emo", "goth", "grunge", "hard-rock", "indie",
        "j-rock", "psych-rock", "punk", "punk-rock", "rock-n-roll", "rockabilly", "power-pop",
        "ska", "black-metal", "death-metal", "grindcore", "heavy-metal", "metal", "metalcore",
        "hardcore", "industrial",
    ],
    "Electronic": [
        "breakbeat", "chicago-house", "deep-house", "detroit-techno", "drum-and-bass", "dubstep",
        "edm", "electro", "electronic", "hardstyle", "house", "idm", "minimal-techno",
        "progressive-house", "techno", "trance", "trip-hop", "garage",
    ],
    "Hip-Hop & R&B": ["hip-hop", "r-n-b"],
    "Latin & World": [
        "latin", "latino", "reggaeton", "salsa", "samba", "pagode", "sertanejo", "forro", "mpb",
        "brazil", "tango", "spanish", "reggae", "dancehall", "afrobeat", "indian", "iranian",
        "malay", "turkish", "world-music",
    ],
    "Country & Folk": [
        "country", "bluegrass", "folk", "honky-tonk", "acoustic", "singer-songwriter", "songwriter",
    ],
    "Jazz, Blues & Soul": ["jazz", "blues", "soul", "funk", "gospel", "disco"],
    "Classical & Ambient": ["classical", "opera", "piano", "ambient", "new-age", "sleep", "study"],
}
# Not mapped on purpose (moods, occasions, kids/comedy, country-name labels):
# anime, british, children, chill, club, comedy, dance, disney, dub, french, german, groove,
# guitar, happy, j-dance, kids, party, pop-film, romance, sad, show-tunes, swedish
RAW_TO_MACRO = {raw: macro for macro, raws in GENRE_MAP.items() for raw in raws}
GENRES = list(GENRE_MAP.keys())

# Fixed hue per genre (never re-assigned, never cycled). Categorical palette, light / dark.
PALETTE_LIGHT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
PALETTE_DARK = ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#0ca30c", "#9085e9", "#e66767"]
GENRE_ORDER = ["Pop", "Rock & Metal", "Electronic", "Hip-Hop & R&B",
               "Latin & World", "Country & Folk", "Jazz, Blues & Soul", "Classical & Ambient"]
assert set(GENRE_ORDER) == set(GENRES)
