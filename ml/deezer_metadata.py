import re
import time
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from pathlib import Path
from threading import Lock

import pandas as pd
import requests

DATA = Path(r"C:\Users\shruti suresh\OneDrive\Desktop\Data mining\fourth\data")
OUT = DATA / "deezer_meta.csv"
API = "https://api.deezer.com"
lock, cache = Lock(), {}
COLS = ["track_id", "deezer_found", "deezer_rank", "duration_gap_s", "artist_fans",
        "release_date", "record_type", "album_nb_tracks", "label",
        "matched_title", "matched_artist", "error"]


def get(path, **params):
    for attempt in range(5):
        r = requests.get(f"{API}/{path}", params=params, timeout=20)
        body = r.json()
        if "error" not in body:
            return body
        if body["error"].get("code") != 4:      # 4 = rate limit
            return None
        time.sleep(3 * (attempt + 1))
    return None


def cached(path):
    with lock:
        if path in cache:
            return cache[path]
    val = get(path)
    with lock:
        cache[path] = val
    return val


def sim(a, b):
    return SequenceMatcher(None, str(a).lower(), str(b).lower()).ratio()


def clean(s):
    return re.sub(r"\(.*?\)|\[.*?\]| - .*", "", str(s)).strip() or str(s)


def match(row):
    artist = str(row.artists).split(";")[0]
    title = clean(row.track_name)
    for q in (f'artist:"{artist}" track:"{title}"', f"{artist} {title}", title):
        res = get("search", q=q, limit=10)
        best = None
        for h in (res or {}).get("data", []):
            t, a = sim(title, clean(h["title"])), sim(artist, h["artist"]["name"])
            gap = abs(h["duration"] - row.duration_ms / 1000)
            score = t + a - min(gap, 60) / 100
            if t >= 0.6 and a >= 0.6 and (best is None or score > best[0]):
                best = (score, gap, h)
        if best:
            return best[1], best[2]
    return None


def work(row):
    out = {"track_id": row.track_id, "deezer_found": 0}
    try:
        m = match(row)
        if m:
            gap, h = m
            artist = cached(f"artist/{h['artist']['id']}") or {}
            album = cached(f"album/{h['album']['id']}") or {}
            out.update(deezer_found=1, deezer_rank=h.get("rank"), duration_gap_s=round(gap, 1),
                       artist_fans=artist.get("nb_fan"), release_date=album.get("release_date"),
                       record_type=album.get("record_type"), album_nb_tracks=album.get("nb_tracks"),
                       label=album.get("label"), matched_title=h["title"],
                       matched_artist=h["artist"]["name"])
    except Exception as e:
        out["error"] = str(e)
    with lock:
        pd.DataFrame([out]).reindex(columns=COLS).to_csv(
            OUT, mode="a", index=False, header=not OUT.exists())
        print(row.track_id, out["deezer_found"], out.get("error", ""))


def main():
    df = pd.read_csv(DATA / "final_dataset.csv", usecols=["track_id", "artists", "track_name", "duration_ms"])
    df = df.drop_duplicates("track_id")
    done = set(pd.read_csv(OUT).track_id) if OUT.exists() else set()
    todo = df[~df.track_id.isin(done)]
    rows = list(todo.itertuples())
    print(len(rows), "tracks to fetch,", len(done), "already done")
    with ThreadPoolExecutor(max_workers=4) as ex:
        for i in range(0, len(rows), 50):          # batches, so Ctrl+C stops quickly
            list(ex.map(work, rows[i:i + 50]))
    print("Done")


if __name__ == "__main__":
    main()