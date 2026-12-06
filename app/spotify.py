"""Spotify helpers.

The embedded player needs NO API key - it only needs the track id. Metadata from the Web API
is optional: set SPOTIFY_CLIENT_ID and SPOTIFY_CLIENT_SECRET to enable it. Spotify restricts
many endpoints for new apps, so every call fails soft and returns None.
"""
import os
import time

_token = {"value": None, "exp": 0.0}


def embed_url(track_id: str) -> str:
    return f"https://open.spotify.com/embed/track/{track_id}?utm_source=generator"


def open_url(track_id: str) -> str:
    return f"https://open.spotify.com/track/{track_id}"


def _get_token() -> str | None:
    import requests

    cid, secret = os.getenv("SPOTIFY_CLIENT_ID"), os.getenv("SPOTIFY_CLIENT_SECRET")
    if not cid or not secret:
        return None
    if _token["value"] and time.time() < _token["exp"] - 30:
        return _token["value"]
    r = requests.post("https://accounts.spotify.com/api/token", data={"grant_type": "client_credentials"},
                      auth=(cid, secret), timeout=8)
    r.raise_for_status()
    j = r.json()
    _token.update(value=j["access_token"], exp=time.time() + j["expires_in"])
    return _token["value"]


def fetch_track_meta(track_id: str) -> dict | None:
    """Album, release date, current popularity and cover image, or None if unavailable."""
    try:
        import requests

        token = _get_token()
        if not token:
            return None
        r = requests.get(f"https://api.spotify.com/v1/tracks/{track_id}",
                         headers={"Authorization": f"Bearer {token}"}, timeout=8)
        if r.status_code != 200:
            return None
        j = r.json()
        images = j.get("album", {}).get("images") or [{}]
        return {
            "album": j["album"]["name"],
            "release_date": j["album"].get("release_date"),
            "popularity": j.get("popularity"),
            "image": images[0].get("url"),
        }
    except Exception:
        return None
