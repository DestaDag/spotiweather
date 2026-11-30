# SpotiWeather (Weather DJ)

[![CI](https://github.com/DestaDag/spotiweather/actions/workflows/ci.yml/badge.svg)](https://github.com/DestaDag/spotiweather/actions/workflows/ci.yml)

A weather-reactive Spotify queue daemon. SpotiWeather reads local weather and active Spotify playback, then tops up the queue with tracks selected to fit both the weather and the music already in context. It does not interrupt the currently playing track.

## Architecture and features

- **Weather client** — Fetches current conditions from OpenWeatherMap with a pooled HTTP session, retries, and an in-memory TTL cache.
- **Weather mapper** — Maps temperature, clouds, precipitation, wind, weather condition, solar elevation, and local time into Spotify audio targets and seed genres. A persistent weather-observation history can activate Vitamin D counter-weather uplift after a configurable gloom streak.
- **SQLite library cache** — Stores source and harvested context tracks, audio features and artist genres, sync timestamps, queue history, playback feedback, weather observations, and spatial resonance events. Uses SQLite WAL mode.
- **Context co-pilot** — Follows the currently playing playlist or album when enabled. Readable contexts contribute tracks directly; restricted playlist contexts are harvested from visible playback/queue tracks and cached incrementally. Context and fallback-library picks are combined using the configured ratio.
- **Spotify playback client** — Handles OAuth, playback and queue inspection, and queue updates. It retries rate-limited/transient API requests and ranks library candidates using audio features where available, then artist genres or track metadata. Harmonic mixing uses Camelot-compatible keys when key metadata is available.
- **Vector scoring** — `vector_scorer.py` uses NumPy audio vectors to blend weather targets with the current track, live manual steering, and context vibe. Candidate selection can incorporate cached-library similarity, Sonic Islands, persisted spatial skip penalties, and positive resonance signals with exponential decay.
- **Harmonic mixing** — `harmonic.py` converts Spotify key/mode metadata to Camelot notation and identifies compatible keys for sequential track selection.
- **Playback feedback and live steering** — `skip_monitor.py` tracks KEEP/SKIP feedback for queued selections, records positive resonance for sufficiently completed daemon selections, and detects manual playback overrides for short-lived steering. The active scoring path applies persisted feedback and resonance data to candidate selection.
- **Configuration, CLI, and logging** — `config.py` loads and validates environment settings; `main.py` provides the `spotiweather` CLI and wires runtime services; `logging_setup.py` supports text and JSON log formats. `__init__.py` exposes the package version.

```mermaid
flowchart LR
    OWM[OpenWeatherMap current conditions] --> Mapper[WeatherAudioMapper]
    History[(SQLite weather history)] --> Mapper
    Spotify[Spotify playback and queue] --> Engine[WeatherDJEngine]
    Mapper --> Targets[Weather audio targets]
    Engine --> Context[Context playlist and live-queue harvesting]
    Context <--> Library[(SQLite LibraryCacheDB)]
    Library --> Candidates[Candidate library]
    Targets --> Scoring[Vector and candidate scoring]
    Spotify --> Scoring
    Candidates --> Scoring
    Scoring --> Queue[Spotify queue]
    Queue --> Spotify
    Spotify --> Feedback[Playback feedback monitor]
    Feedback --> Library
    Library --> Scoring
```

### Configuration notes

`OWM_MAX_DAILY_REQUESTS` and `OWM_CACHE_PATH` are currently parsed configuration values but are not wired into the weather client. Weather responses are cached in memory for `WEATHER_CACHE_TTL_SECONDS`; there is no persisted daily quota enforcement. Likewise, `SKIP_MONITOR_ENABLED`, `SKIP_POLL_INTERVAL_SECONDS`, `SKIP_COMPLETION_THRESHOLD`, and `SKIP_INITIAL_WEIGHT` are parsed but are not currently wired into the playback cycle. They remain in `.env.example` to reflect the full configuration parser.

## Prerequisites

- Python 3.10 or newer
- Spotify account and a Spotify Developer application with the redirect URI `http://127.0.0.1:8888/callback`
- OpenWeatherMap API key
- Spotify Premium may be required for Spotify playback queue control, depending on the account and API access

## Installation and configuration

Linux/macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
```

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
copy .env.example .env
```

For a runtime-only installation, use `pip install -e .` instead. Edit `.env` and set `OWM_API_KEY`, either `OWM_CITY` or both `OWM_LAT` and `OWM_LON`, plus `SPOTIFY_CLIENT_ID`, `SPOTIFY_CLIENT_SECRET`, and `SPOTIFY_REDIRECT_URI`. `SPOTIFY_SOURCE_PLAYLIST_ID` is optional; `liked` selects Liked Songs.

## Running

Start playback in Spotify on the device you want the daemon to manage. Use `--env-file` when the `.env` file is not in the working directory.

```bash
# Inspect supported options
spotiweather --help

# Run one inspection/queue cycle
spotiweather --env-file .env --once

# Keep managing the queue
spotiweather --env-file .env

# Force-refresh the configured source library into SQLite, then exit
spotiweather --env-file .env --sync-library

# Inspect Sonic Islands in the cached source library, then exit
spotiweather --env-file .env --islands
```

After editable installation, the module invocation is also available:

```bash
python -m weather_dj.main --env-file .env --once
```

## Queue and library behavior

- `QUEUE_MODE=managed` (default) counts Weather DJ tracks and active manually queued tracks toward the replenishment threshold. `QUEUE_MODE=total` counts every upcoming track Spotify returns.
- When following a directly readable playlist or album, `CONTEXT_PLAYLIST_RATIO` controls the share of the requested batch drawn from that context; remaining picks come from `SPOTIFY_SOURCE_PLAYLIST_ID` when configured. If a personalized Spotify playlist cannot be read, visible context tracks are harvested and used to mirror its vibe.
- Current-track, manual-queue, and context-vibe steering weights adjust the target vector. Harmonic selection anchors to a relevant queued track or the currently playing track when key metadata is available.
- `LIBRARY_DB_PATH` defaults to `.library_cache.sqlite3`; `LIBRARY_SYNC_TTL_SECONDS` defaults to six hours. `--sync-library` forces a source refresh. Local cache and OAuth token files are ignored by Git.

## Tests

Run the test suite from the repository root:

```bash
pytest -v
```
