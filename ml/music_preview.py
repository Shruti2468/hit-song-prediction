import time
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from pathlib import Path
from threading import Lock

import pandas as pd
import requests

OUT = Path("previews")
LOG = Path("download_log.csv")
API = "https://api.deezer.com/search"
lock = Lock()


def similar(a, b):
    return SequenceMatcher(None, str(a).lower(), str(b).lower()).ratio()


def search(query):
    for attempt in range(4):
        r = requests.get(API, params={"q": query, "limit": 10}, timeout=20)
        r.raise_for_status()
        body = r.json()
        if "error" not in body:
            return body.get("data", [])
        if body["error"].get("code") != 4:  # 4 = rate limit
            raise RuntimeError(body["error"])
        time.sleep(5 * (attempt + 1))
    raise RuntimeError("rate limited")


def best_match(row):
    artist = str(row.artists).split(";")[0]
    title = str(row.track_name)
    hits = search(f'artist:"{artist}" track:"{title}"') or search(f"{artist} {title}")
    scored = []
    for h in hits:
        if not h.get("preview"):
            continue
        t = similar(title, h["title"])
        a = similar(artist, h["artist"]["name"])
        gap = abs(h["duration"] - row.duration_ms / 1000)
        if t >= 0.6 and a >= 0.6:
            scored.append((t + a - min(gap, 60) / 100, gap, h))
    return max(scored, key=lambda s: s[0]) if scored else None


def work(row):
    target = OUT / f"{row.track_id}.mp3"
    if target.exists():
        return
    entry = {"track_id": row.track_id, "status": "not_found"}
    try:
        match = best_match(row)
        if match:
            _, gap, hit = match
            audio = requests.get(hit["preview"], timeout=30)
            audio.raise_for_status()
            tmp = target.with_suffix(".part")
            tmp.write_bytes(audio.content)
            tmp.replace(target)
            entry.update(status="ok", matched_title=hit["title"],
                         matched_artist=hit["artist"]["name"],
                         duration_gap_s=round(gap, 1))
    except Exception as e:
        entry["status"] = f"error: {e}"
    with lock:
        print(row.track_id, entry["status"])
        pd.DataFrame([entry]).reindex(columns=[
            "track_id", "status", "matched_title", "matched_artist", "duration_gap_s"
        ]).to_csv(LOG, mode="a", index=False, header=not LOG.exists())


def main(path):
    df = pd.read_csv(path).drop_duplicates("track_id")
    OUT.mkdir(exist_ok=True)
    ex = ThreadPoolExecutor(max_workers=5)
    try:
        for i in range(0, len(df), 50):  # batches, so Ctrl+C stops quickly
            list(ex.map(work, df.iloc[i:i + 50].itertuples()))
    finally:
        ex.shutdown(cancel_futures=True)
    print("Done")


if __name__ == "__main__":
    main(r"C:\Users\shruti suresh\OneDrive\Desktop\Data mining\fourth\data\dataset.csv")