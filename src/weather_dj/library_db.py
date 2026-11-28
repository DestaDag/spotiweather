from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    from weather_dj.spotify_client import TrackItem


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
                """
            )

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

    def upsert_audio_features(self, features_by_id: dict[str, dict[str, float]]) -> None:
        if not features_by_id:
            return
        now = time.time()
        with self._lock, self._conn:
            self._conn.executemany(
                """
                INSERT INTO audio_params (
                    track_id, valence, energy, acousticness, danceability, tempo,
                    has_spotify_features, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, 1, ?)
                ON CONFLICT(track_id) DO UPDATE SET
                    valence = excluded.valence,
                    energy = excluded.energy,
                    acousticness = excluded.acousticness,
                    danceability = excluded.danceability,
                    tempo = excluded.tempo,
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

    def close(self) -> None:
        with self._lock:
            self._conn.close()
