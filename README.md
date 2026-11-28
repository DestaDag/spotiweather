# SpotiWeather (Weather DJ)

A weather-reactive Spotify queue daemon that continuously samples local atmospheric conditions and queues mood-matched tracks into your active Spotify playback without interrupting the currently playing song.

---

## Overview & Architecture

SpotiWeather is organized around four core runtime modules (backed by a local SQLite library cache):

- **`weather_client.py`** (`WeatherClient`): Fetches current weather from OpenWeatherMap (`/data/2.5/weather`) with connection pooling, retries, TTL caching, and daily request-quota protection persisted in `.weather_cache.json`.
- **`mapper.py`** (`WeatherAudioMapper`): Deterministically maps temperature, cloud cover, precipitation, wind speed, and weather condition codes into `AudioTargets` (`valence`, `energy`, `acousticness`, `danceability`, `tempo_bpm`, `seed_genres`, and `mood_profile`).
- **`spotify_client.py`** (`SpotifyPlaybackClient`): Spotipy OAuth 2.0 wrapper with explicit HTTP 429 `Retry-After` backoff, playback/queue inspection, 3-tier track scoring (audio features → artist genres → local duration/popularity metadata heuristic), and SQLite cache integration.
- **`engine.py`** (`WeatherDJEngine`): Polls active Spotify playback at `POLL_INTERVAL_SECONDS`; when the upcoming queue drops below `MIN_QUEUE_THRESHOLD`, it fetches weather, computes audio targets, selects non-recent tracks, and enqueues `TRACKS_TO_ENQUEUE` tracks.
- **`library_db.py`** (`LibraryCacheDB`): Persistent SQLite (`WAL` mode) cache for source playlist tracks, audio parameters, sync timestamps, and `queue_history` deduplication across restarts.

---

## Prerequisites

- **Python 3.10+**
- **Spotify Premium account** (required by the Spotify Web API to read/modify the playback queue)
- **OpenWeatherMap API key** (free tier works; protected by local caching and daily quota limits)
- **Spotify Developer App** configured with Redirect URI:
  `http://127.0.0.1:8888/callback`

---

## Installation & Configuration

### Linux / macOS
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

### Windows (PowerShell)
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

Edit `.env` and fill in your `OWM_API_KEY`, location (`OWM_CITY` or `OWM_LAT` / `OWM_LON`), `SPOTIFY_CLIENT_ID`, `SPOTIFY_CLIENT_SECRET`, and `SPOTIFY_SOURCE_PLAYLIST_ID`.

---

## Running the App

Make sure Spotify is open and actively playing a track on a device before running `--once` or daemon mode.

### Linux / macOS
```bash
# Force-sync your source playlist / liked songs into the local SQLite cache
PYTHONPATH=src python -m weather_dj.main --env-file .env --sync-library

# Run a single inspection & queue cycle and exit
PYTHONPATH=src python -m weather_dj.main --env-file .env --once

# Run continuously as a background daemon
PYTHONPATH=src python -m weather_dj.main --env-file .env
```

### Windows (PowerShell)
```powershell
$env:PYTHONPATH = "src"

# Force-sync your source playlist / liked songs into the local SQLite cache
python -m weather_dj.main --env-file .env --sync-library

# Run a single inspection & queue cycle and exit
python -m weather_dj.main --env-file .env --once

# Run continuously as a background daemon
python -m weather_dj.main --env-file .env
```

---

## Operational Notes

- **`QUEUE_MODE=managed` vs `total`**:
  Spotify's `/me/player/queue` endpoint returns not only explicitly queued tracks, but also upcoming context tracks from the active playlist or album.
  - `managed` (default) counts only tracks queued by Weather DJ (tracked via `queue_history`), ensuring weather-matched tracks keep replenishing even when playing from a large playlist.
  - `total` counts all upcoming tracks returned by Spotify's queue endpoint.

- **Source Playlist (`SPOTIFY_SOURCE_PLAYLIST_ID`)**:
  Set `SPOTIFY_SOURCE_PLAYLIST_ID=liked` to draw from your Liked Songs, or pass a user-created playlist ID/URL. Spotify-owned algorithmic playlists (such as `37i9dQZF...` mixes/radio) return `0` tracks to apps in Spotify Development Mode.

- **OpenWeatherMap Daily Quota Protection**:
  `WEATHER_CACHE_TTL_SECONDS` (default `300`s) avoids redundant weather requests between poll cycles, and `OWM_MAX_DAILY_REQUESTS` (default `1000`) enforces a hard daily ceiling persisted in `.weather_cache.json`.

- **Local SQLite Library Cache**:
  `LIBRARY_DB_PATH` (default `.library_cache.sqlite3`) and `LIBRARY_SYNC_TTL_SECONDS` (default `21600`s / 6 hours) cache playlist tracks and audio metadata locally so cycles score tracks without repeated Spotify API calls and gracefully fall back to stale cache data during network outages or HTTP 429 rate limits.
