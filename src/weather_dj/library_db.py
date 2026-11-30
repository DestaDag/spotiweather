from __future__ import annotations

import json
import sqlite3
import threading
import time
from datetime import timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from weather_dj.spotify_client import TrackItem
    from weather_dj.weather_client import WeatherData


_GLOOMY_CONDITIONS: frozenset[str] = frozenset(
    {"rain", "drizzle", "thunderstorm", "snow", "mist", "fog", "haze"}
)


def is_gloomy_weather(weather: WeatherData) -> bool:
    """Return True when atmospheric conditions represent overcast, wet, or gloomy weather."""
    return (
        weather.cloud_cover_pct >= 65
        or weather.precipitation_mm_h > 0.0
        or weather.condition_main.lower() in _GLOOMY_CONDITIONS
        or (200 <= weather.condition_id < 782)
    )


class LibraryCacheDB:
    """
    Persistent SQLite cache for source playlist tracks, audio features,
    artist genres, sync state, and recent queue history.
    """

    def __init__(self, db_path: str = ".library_cache.sqlite3") -> None:
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS tracks (
                    track_id TEXT PRIMARY KEY,
                    uri TEXT NOT NULL,
                    name TEXT NOT NULL,
                    artists_json TEXT NOT NULL,
                    artist_ids_json TEXT NOT NULL,
                    duration_ms INTEGER NOT NULL,
                    popularity INTEGER NOT NULL,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS source_tracks (
                    source_key TEXT NOT NULL,
                    track_id TEXT NOT NULL,
                    position INTEGER NOT NULL,
                    PRIMARY KEY (source_key, track_id)
                );

                CREATE INDEX IF NOT EXISTS idx_source_tracks_pos
                    ON source_tracks (source_key, position);

                CREATE TABLE IF NOT EXISTS audio_params (
                    track_id TEXT PRIMARY KEY,
                    valence REAL,
                    energy REAL,
                    acousticness REAL,
                    danceability REAL,
                    tempo REAL,
                    instrumentalness REAL,
                    key INTEGER,
                    mode INTEGER,
                    artist_genres_json TEXT,
                    has_spotify_features INTEGER NOT NULL DEFAULT 0,
                    updated_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sync_state (
                    source_key TEXT PRIMARY KEY,
                    last_synced_at REAL NOT NULL,
                    track_count INTEGER NOT NULL
                );

                CREATE TABLE IF NOT EXISTS queue_history (
                    track_id TEXT PRIMARY KEY,
                    last_queued_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS queued_weather_context (
                    track_id TEXT PRIMARY KEY,
                    mood_profile TEXT,
                    weather_vector_json TEXT NOT NULL,
                    queued_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS track_feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    track_id TEXT NOT NULL,
                    outcome TEXT NOT NULL CHECK(outcome IN ('skip', 'keep')),
                    played_ms INTEGER NOT NULL,
                    mood_profile TEXT,
                    weather_vector_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_track_feedback_track_created
                    ON track_feedback (track_id, created_at);

                CREATE TABLE IF NOT EXISTS weather_history (
                    observed_at REAL PRIMARY KEY,
                    location_name TEXT,
                    condition_main TEXT,
                    cloud_cover_pct INTEGER,
                    precipitation_mm_h REAL,
                    temperature_c REAL,
                    is_gloomy INTEGER NOT NULL CHECK(is_gloomy IN (0, 1))
                );

                CREATE TABLE IF NOT EXISTS spatial_skip_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    track_id TEXT NOT NULL,
                    skipped_at REAL NOT NULL,
                    completion_ratio REAL NOT NULL,
                    audio_vector_json TEXT NOT NULL,
                    weather_vector_json TEXT NOT NULL,
                    initial_weight REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS spatial_resonance_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    track_id TEXT NOT NULL,
                    recorded_at REAL NOT NULL,
                    source TEXT NOT NULL CHECK(source IN ('completion', 'manual_override', 'manual_queue')),
                    audio_vector_json TEXT NOT NULL,
                    weather_vector_json TEXT NOT NULL,
                    initial_weight REAL NOT NULL
                );
                """
            )
            for col_ddl in (
                "ALTER TABLE audio_params ADD COLUMN instrumentalness REAL",
                "ALTER TABLE audio_params ADD COLUMN key INTEGER",
                "ALTER TABLE audio_params ADD COLUMN mode INTEGER",
            ):
                try:
                    self._conn.execute(col_ddl)
                except sqlite3.OperationalError:
                    pass
            resonance_schema = self._conn.execute(
                "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'spatial_resonance_events'"
            ).fetchone()
            if resonance_schema and "manual_queue" not in str(resonance_schema["sql"]):
                self._conn.execute("ALTER TABLE spatial_resonance_events RENAME TO spatial_resonance_events_old")
                self._conn.execute(
                    """
                    CREATE TABLE spatial_resonance_events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        track_id TEXT NOT NULL,
                        recorded_at REAL NOT NULL,
                        source TEXT NOT NULL CHECK(source IN ('completion', 'manual_override', 'manual_queue')),
                        audio_vector_json TEXT NOT NULL,
                        weather_vector_json TEXT NOT NULL,
                        initial_weight REAL NOT NULL
                    )
                    """
                )
                self._conn.execute(
                    """
                    INSERT INTO spatial_resonance_events
                        (id, track_id, recorded_at, source, audio_vector_json,
                         weather_vector_json, initial_weight)
                    SELECT id, track_id, recorded_at, source, audio_vector_json,
                           weather_vector_json, initial_weight
                    FROM spatial_resonance_events_old
                    """
                )
                self._conn.execute("DROP TABLE spatial_resonance_events_old")

    def is_source_fresh(self, source_key: str, ttl_seconds: int) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT last_synced_at, track_count FROM sync_state WHERE source_key = ?",
                (source_key,),
            ).fetchone()
        if row is None or int(row["track_count"]) <= 0:
            return False
        return (time.time() - float(row["last_synced_at"])) < ttl_seconds

    def has_cached_tracks(self, source_key: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM source_tracks WHERE source_key = ? LIMIT 1",
                (source_key,),
            ).fetchone()
        return row is not None

    def get_source_sync_timestamp(self, source_key: str) -> Optional[float]:
        with self._lock:
            row = self._conn.execute(
                "SELECT last_synced_at FROM sync_state WHERE source_key = ?",
                (source_key,),
            ).fetchone()
        return float(row["last_synced_at"]) if row is not None else None

    def upsert_source_tracks(self, source_key: str, tracks: list[TrackItem]) -> None:
        now = time.time()
        with self._lock, self._conn:
            self._conn.executemany(
                """
                INSERT INTO tracks (
                    track_id, uri, name, artists_json, artist_ids_json,
                    duration_ms, popularity, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(track_id) DO UPDATE SET
                    uri = excluded.uri,
                    name = excluded.name,
                    artists_json = excluded.artists_json,
                    artist_ids_json = excluded.artist_ids_json,
                    duration_ms = excluded.duration_ms,
                    popularity = excluded.popularity,
                    updated_at = excluded.updated_at
                """,
                [
                    (
                        t.track_id,
                        t.uri,
                        t.name,
                        json.dumps(list(t.artists)),
                        json.dumps(list(t.artist_ids)),
                        t.duration_ms,
                        t.popularity,
                        now,
                    )
                    for t in tracks
                ],
            )
            self._conn.execute(
                "DELETE FROM source_tracks WHERE source_key = ?",
                (source_key,),
            )
            self._conn.executemany(
                "INSERT INTO source_tracks (source_key, track_id, position) VALUES (?, ?, ?)",
                [(source_key, t.track_id, pos) for pos, t in enumerate(tracks)],
            )
            self._conn.execute(
                """
                INSERT INTO sync_state (source_key, last_synced_at, track_count)
                VALUES (?, ?, ?)
                ON CONFLICT(source_key) DO UPDATE SET
                    last_synced_at = excluded.last_synced_at,
                    track_count = excluded.track_count
                """,
                (source_key, now, len(tracks)),
            )

    def append_context_tracks(self, context_uri: str, tracks: list[TrackItem]) -> int:
        """Append newly observed context tracks while preserving earlier discoveries."""
        if not tracks:
            return 0
        unique_by_id: dict[str, TrackItem] = {}
        for track in tracks:
            unique_by_id.setdefault(track.track_id, track)
        unique_tracks = list(unique_by_id.values())
        now = time.time()
        with self._lock, self._conn:
            existing_ids: set[str] = set()
            for start in range(0, len(unique_tracks), 500):
                batch = unique_tracks[start : start + 500]
                placeholders = ",".join("?" for _ in batch)
                existing_rows = self._conn.execute(
                    f"SELECT track_id FROM source_tracks WHERE source_key = ? AND track_id IN ({placeholders})",
                    [context_uri, *(track.track_id for track in batch)],
                ).fetchall()
                existing_ids.update(str(row["track_id"]) for row in existing_rows)
            new_tracks = [
                track for track in unique_tracks if track.track_id not in existing_ids
            ]
            if not new_tracks:
                return 0
            self._conn.executemany(
                """
                INSERT INTO tracks (
                    track_id, uri, name, artists_json, artist_ids_json,
                    duration_ms, popularity, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(track_id) DO UPDATE SET
                    uri = excluded.uri,
                    name = excluded.name,
                    artists_json = excluded.artists_json,
                    artist_ids_json = excluded.artist_ids_json,
                    duration_ms = excluded.duration_ms,
                    popularity = excluded.popularity,
                    updated_at = excluded.updated_at
                """,
                [
                    (
                        track.track_id,
                        track.uri,
                        track.name,
                        json.dumps(list(track.artists)),
                        json.dumps(list(track.artist_ids)),
                        track.duration_ms,
                        track.popularity,
                        now,
                    )
                    for track in new_tracks
                ],
            )
            position_row = self._conn.execute(
                "SELECT COALESCE(MAX(position), -1) AS max_position FROM source_tracks WHERE source_key = ?",
                (context_uri,),
            ).fetchone()
            start_position = int(position_row["max_position"]) + 1
            self._conn.executemany(
                "INSERT INTO source_tracks (source_key, track_id, position) VALUES (?, ?, ?)",
                [
                    (context_uri, track.track_id, start_position + index)
                    for index, track in enumerate(new_tracks)
                ],
            )
            track_count = int(
                self._conn.execute(
                    "SELECT COUNT(*) FROM source_tracks WHERE source_key = ?",
                    (context_uri,),
                ).fetchone()[0]
            )
            self._conn.execute(
                """
                INSERT INTO sync_state (source_key, last_synced_at, track_count)
                VALUES (?, ?, ?)
                ON CONFLICT(source_key) DO UPDATE SET
                    last_synced_at = excluded.last_synced_at,
                    track_count = excluded.track_count
                """,
                (context_uri, now, track_count),
            )
        return len(new_tracks)

    def get_tracks_for_source(
        self, source_key: str
    ) -> list[tuple[TrackItem, Optional[dict[str, Any]]]]:
        from weather_dj.spotify_client import TrackItem

        with self._lock:
            rows = self._conn.execute(
                """
                SELECT
                    t.track_id,
                    t.uri,
                    t.name,
                    t.artists_json,
                    t.artist_ids_json,
                    t.duration_ms,
                    t.popularity,
                    a.valence,
                    a.energy,
                    a.acousticness,
                    a.danceability,
                    a.tempo,
                    a.instrumentalness,
                    a.key,
                    a.mode,
                    a.artist_genres_json,
                    a.has_spotify_features
                FROM source_tracks st
                JOIN tracks t ON t.track_id = st.track_id
                LEFT JOIN audio_params a ON a.track_id = st.track_id
                WHERE st.source_key = ?
                ORDER BY st.position ASC
                """,
                (source_key,),
            ).fetchall()

        results: list[tuple[TrackItem, Optional[dict[str, Any]]]] = []
        for row in rows:
            track = TrackItem(
                uri=str(row["uri"]),
                track_id=str(row["track_id"]),
                name=str(row["name"]),
                artists=tuple(json.loads(row["artists_json"])),
                duration_ms=int(row["duration_ms"]),
                artist_ids=tuple(json.loads(row["artist_ids_json"])),
                popularity=int(row["popularity"]),
            )
            has_features = row["has_spotify_features"]
            genres_json = row["artist_genres_json"]
            if has_features is None and genres_json is None:
                params: Optional[dict[str, Any]] = None
            else:
                params = {
                    "has_spotify_features": int(has_features or 0),
                    "valence": row["valence"],
                    "energy": row["energy"],
                    "acousticness": row["acousticness"],
                    "danceability": row["danceability"],
                    "tempo": row["tempo"],
                    "instrumentalness": row["instrumentalness"],
                    "key": row["key"],
                    "mode": row["mode"],
                    "artist_genres": tuple(json.loads(genres_json)) if genres_json else (),
                }
            results.append((track, params))
        return results

    def get_track_ids_missing_features(self, track_ids: list[str]) -> list[str]:
        if not track_ids:
            return []
        present: set[str] = set()
        with self._lock:
            for i in range(0, len(track_ids), 500):
                batch = track_ids[i : i + 500]
                placeholders = ",".join("?" for _ in batch)
                rows = self._conn.execute(
                    f"SELECT track_id FROM audio_params WHERE has_spotify_features = 1 AND track_id IN ({placeholders})",
                    batch,
                ).fetchall()
                present.update(str(r["track_id"]) for r in rows)
        return [tid for tid in track_ids if tid not in present]

    def get_audio_params_for_track(self, track_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                """
                SELECT valence, energy, acousticness, danceability, tempo,
                       instrumentalness, key, mode, artist_genres_json, has_spotify_features
                FROM audio_params
                WHERE track_id = ?
                """,
                (track_id,),
            ).fetchone()
        if row is None:
            return None
        genres_json = row["artist_genres_json"]
        return {
            "has_spotify_features": int(row["has_spotify_features"] or 0),
            "valence": row["valence"],
            "energy": row["energy"],
            "acousticness": row["acousticness"],
            "danceability": row["danceability"],
            "tempo": row["tempo"],
            "instrumentalness": row["instrumentalness"],
            "key": row["key"],
            "mode": row["mode"],
            "artist_genres": tuple(json.loads(genres_json)) if genres_json else (),
        }

    def upsert_audio_features(self, features_by_id: dict[str, dict[str, Any]]) -> None:
        if not features_by_id:
            return
        now = time.time()
        with self._lock, self._conn:
            self._conn.executemany(
                """
                INSERT INTO audio_params (
                    track_id, valence, energy, acousticness, danceability, tempo,
                    instrumentalness, key, mode, has_spotify_features, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                ON CONFLICT(track_id) DO UPDATE SET
                    valence = excluded.valence,
                    energy = excluded.energy,
                    acousticness = excluded.acousticness,
                    danceability = excluded.danceability,
                    tempo = excluded.tempo,
                    instrumentalness = excluded.instrumentalness,
                    key = excluded.key,
                    mode = excluded.mode,
                    has_spotify_features = 1,
                    updated_at = excluded.updated_at
                """,
                [
                    (
                        tid,
                        float(feat.get("valence", 0.5)),
                        float(feat.get("energy", 0.5)),
                        float(feat.get("acousticness", 0.5)),
                        float(feat.get("danceability", 0.5)),
                        float(feat.get("tempo", 110.0)),
                        float(feat.get("instrumentalness", 0.25)),
                        int(feat["key"]) if feat.get("key") is not None else None,
                        int(feat["mode"]) if feat.get("mode") is not None else None,
                        now,
                    )
                    for tid, feat in features_by_id.items()
                ],
            )

    def upsert_artist_genres(self, genres_by_track_id: dict[str, tuple[str, ...]]) -> None:
        if not genres_by_track_id:
            return
        now = time.time()
        with self._lock, self._conn:
            self._conn.executemany(
                """
                INSERT INTO audio_params (
                    track_id, artist_genres_json, has_spotify_features, updated_at
                ) VALUES (?, ?, 0, ?)
                ON CONFLICT(track_id) DO UPDATE SET
                    artist_genres_json = excluded.artist_genres_json,
                    updated_at = excluded.updated_at
                """,
                [
                    (tid, json.dumps(list(genres)), now)
                    for tid, genres in genres_by_track_id.items()
                ],
            )

    def record_queued(self, track_ids: list[str]) -> None:
        if not track_ids:
            return
        now = time.time()
        with self._lock, self._conn:
            self._conn.executemany(
                """
                INSERT INTO queue_history (track_id, last_queued_at)
                VALUES (?, ?)
                ON CONFLICT(track_id) DO UPDATE SET
                    last_queued_at = excluded.last_queued_at
                """,
                [(tid, now) for tid in track_ids],
            )

    def get_recently_queued_ids(self, limit: int) -> list[str]:
        if limit <= 0:
            return []
        with self._lock:
            rows = self._conn.execute(
                "SELECT track_id FROM queue_history ORDER BY last_queued_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [str(r["track_id"]) for r in rows]

    def save_queued_context(
        self, track_id: str, mood_profile: str, weather_vector: dict[str, float]
    ) -> None:
        now = time.time()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO queued_weather_context (
                    track_id, mood_profile, weather_vector_json, queued_at
                ) VALUES (?, ?, ?, ?)
                ON CONFLICT(track_id) DO UPDATE SET
                    mood_profile = excluded.mood_profile,
                    weather_vector_json = excluded.weather_vector_json,
                    queued_at = excluded.queued_at
                """,
                (track_id, mood_profile, json.dumps(weather_vector), now),
            )

    def get_queued_context(self, track_id: str) -> Optional[tuple[str, dict[str, float]]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT mood_profile, weather_vector_json FROM queued_weather_context WHERE track_id = ?",
                (track_id,),
            ).fetchone()
        if row is None:
            return None
        return (
            str(row["mood_profile"] or ""),
            {str(k): float(v) for k, v in json.loads(row["weather_vector_json"]).items()},
        )

    def record_feedback(
        self,
        track_id: str,
        outcome: str,
        played_ms: int,
        mood_profile: str,
        weather_vector: dict[str, float],
    ) -> None:
        now = time.time()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO track_feedback (
                    track_id, outcome, played_ms, mood_profile, weather_vector_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (track_id, outcome, int(played_ms), mood_profile, json.dumps(weather_vector), now),
            )

    def get_feedback_for_tracks(
        self, track_ids: list[str]
    ) -> dict[str, list[dict[str, Any]]]:
        result: dict[str, list[dict[str, Any]]] = {}
        if not track_ids:
            return result
        with self._lock:
            for i in range(0, len(track_ids), 500):
                batch = track_ids[i : i + 500]
                placeholders = ",".join("?" for _ in batch)
                rows = self._conn.execute(
                    f"""
                    SELECT track_id, outcome, played_ms, mood_profile, weather_vector_json, created_at
                    FROM track_feedback
                    WHERE track_id IN ({placeholders})
                    ORDER BY created_at DESC
                    """,
                    batch,
                ).fetchall()
                for row in rows:
                    tid = str(row["track_id"])
                    result.setdefault(tid, []).append(
                        {
                            "outcome": str(row["outcome"]),
                            "played_ms": int(row["played_ms"]),
                            "mood_profile": str(row["mood_profile"] or ""),
                            "weather_vector": {
                                str(k): float(v)
                                for k, v in json.loads(row["weather_vector_json"]).items()
                            },
                            "created_at": float(row["created_at"]),
                        }
                    )
        return result

    def record_weather_observation(self, weather: WeatherData, is_gloomy: bool) -> None:
        dt = weather.observed_at
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        observed_epoch = dt.timestamp()
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT OR IGNORE INTO weather_history (
                    observed_at,
                    location_name,
                    condition_main,
                    cloud_cover_pct,
                    precipitation_mm_h,
                    temperature_c,
                    is_gloomy
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    observed_epoch,
                    weather.location_name,
                    weather.condition_main,
                    int(weather.cloud_cover_pct),
                    float(weather.precipitation_mm_h),
                    float(weather.temperature_c),
                    1 if is_gloomy else 0,
                ),
            )

    def record_spatial_skip(
        self,
        track_id: str,
        completion_ratio: float,
        audio_vector: list[float],
        weather_vector: list[float],
        initial_weight: float,
        skipped_at: Optional[float] = None,
    ) -> None:
        at = time.time() if skipped_at is None else skipped_at
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO spatial_skip_events (
                    track_id, skipped_at, completion_ratio, audio_vector_json,
                    weather_vector_json, initial_weight
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    track_id,
                    at,
                    completion_ratio,
                    json.dumps(audio_vector),
                    json.dumps(weather_vector),
                    initial_weight,
                ),
            )

    def get_active_spatial_skips(
        self,
        now_epoch: Optional[float] = None,
        half_life_hours: float = 72.0,
        min_active_weight: float = 0.01,
    ) -> list[dict[str, Any]]:
        now = time.time() if now_epoch is None else now_epoch
        import math

        ln2 = math.log(2)
        results: list[dict[str, Any]] = []

        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM spatial_skip_events ORDER BY skipped_at DESC"
            ).fetchall()

        expired_ids = []
        for row in rows:
            t_k = float(row["skipped_at"])
            w_0 = float(row["initial_weight"])
            # w_k(t) = w_0 * exp(-ln2 * (t - t_k) / (3600 * T_1/2))
            dt_hours = max(0.0, (now - t_k) / 3600.0)
            weight = w_0 * math.exp(-ln2 * dt_hours / half_life_hours)

            if weight < min_active_weight:
                expired_ids.append(row["id"])
                continue

            results.append(
                {
                    "track_id": row["track_id"],
                    "skipped_at": t_k,
                    "completion_ratio": row["completion_ratio"],
                    "audio_vector": json.loads(row["audio_vector_json"]),
                    "weather_vector": json.loads(row["weather_vector_json"]),
                    "initial_weight": w_0,
                    "current_weight": weight,
                }
            )

        if expired_ids:
            with self._lock, self._conn:
                placeholders = ",".join("?" for _ in expired_ids)
                self._conn.execute(
                    f"DELETE FROM spatial_skip_events WHERE id IN ({placeholders})",
                    expired_ids,
                )

        return results

    def record_spatial_resonance(
        self,
        track_id: str,
        source: str,
        audio_vector: list[float],
        weather_vector: list[float],
        initial_weight: float,
        recorded_at: Optional[float] = None,
    ) -> None:
        if source not in {"completion", "manual_override", "manual_queue"}:
            raise ValueError(f"Unsupported spatial resonance source: {source!r}")
        at = time.time() if recorded_at is None else float(recorded_at)
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO spatial_resonance_events (
                    track_id, recorded_at, source, audio_vector_json,
                    weather_vector_json, initial_weight
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    track_id,
                    at,
                    source,
                    json.dumps(audio_vector),
                    json.dumps(weather_vector),
                    float(initial_weight),
                ),
            )

    def get_active_spatial_resonances(
        self,
        now_epoch: Optional[float] = None,
        half_life_hours: float = 72.0,
        min_active_weight: float = 0.01,
    ) -> list[dict[str, Any]]:
        import math

        now = time.time() if now_epoch is None else float(now_epoch)
        ln2 = math.log(2)
        results: list[dict[str, Any]] = []
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM spatial_resonance_events ORDER BY recorded_at DESC"
            ).fetchall()

        expired_ids: list[int] = []
        for row in rows:
            recorded_at = float(row["recorded_at"])
            initial_weight = float(row["initial_weight"])
            age_hours = max(0.0, (now - recorded_at) / 3600.0)
            weight = initial_weight * math.exp(-ln2 * age_hours / half_life_hours)
            if weight < min_active_weight:
                expired_ids.append(int(row["id"]))
                continue
            results.append(
                {
                    "track_id": str(row["track_id"]),
                    "recorded_at": recorded_at,
                    "source": str(row["source"]),
                    "audio_vector": json.loads(row["audio_vector_json"]),
                    "weather_vector": json.loads(row["weather_vector_json"]),
                    "initial_weight": initial_weight,
                    "current_weight": weight,
                }
            )

        if expired_ids:
            with self._lock, self._conn:
                placeholders = ",".join("?" for _ in expired_ids)
                self._conn.execute(
                    f"DELETE FROM spatial_resonance_events WHERE id IN ({placeholders})",
                    expired_ids,
                )
        return results

    def get_gloom_streak_hours(
        self,
        now_epoch: Optional[float] = None,
        max_gap_hours: float = 36.0,
    ) -> float:
        reference_now = time.time() if now_epoch is None else float(now_epoch)
        max_gap_seconds = max(0.0, float(max_gap_hours)) * 3600.0

        with self._lock:
            rows = self._conn.execute(
                """
                SELECT observed_at, is_gloomy
                FROM weather_history
                ORDER BY observed_at DESC
                """
            ).fetchall()

        if not rows:
            return 0.0

        latest_ts = float(rows[0]["observed_at"])
        if int(rows[0]["is_gloomy"]) != 1:
            return 0.0
        if (reference_now - latest_ts) > max_gap_seconds:
            return 0.0

        earliest_ts = latest_ts
        prev_ts = latest_ts
        for row in rows[1:]:
            if int(row["is_gloomy"]) != 1:
                break
            ts = float(row["observed_at"])
            if (prev_ts - ts) > max_gap_seconds:
                break
            earliest_ts = ts
            prev_ts = ts

        return max(0.0, (latest_ts - earliest_ts) / 3600.0)

    def close(self) -> None:
        with self._lock:
            self._conn.close()
