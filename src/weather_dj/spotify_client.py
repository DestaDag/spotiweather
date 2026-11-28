from __future__ import annotations

import logging
import random
import re
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Optional, TypeVar

import requests
import spotipy
from spotipy.exceptions import SpotifyException
from spotipy.oauth2 import SpotifyOAuth

from weather_dj.mapper import AudioTargets

if TYPE_CHECKING:
    from weather_dj.library_db import LibraryCacheDB

logger = logging.getLogger(__name__)

T = TypeVar("T")

REQUIRED_SCOPES = (
    "user-read-playback-state "
    "user-modify-playback-state "
    "playlist-read-private "
    "playlist-read-collaborative "
    "user-library-read"
)

_PLAYLIST_URL_RE = re.compile(r"(?:playlist[/:])([A-Za-z0-9]+)")


class SpotifyClientError(RuntimeError):
    """Raised when a Spotify API call fails after exhausting retries."""


@dataclass(frozen=True, slots=True)
class TrackItem:
    uri: str
    track_id: str
    name: str
    artists: tuple[str, ...]
    duration_ms: int
    artist_ids: tuple[str, ...] = ()
    popularity: int = 50

    @property
    def display_name(self) -> str:
        artist_str = ", ".join(self.artists) if self.artists else "Unknown Artist"
        return f"{artist_str} - {self.name}"


@dataclass(frozen=True, slots=True)
class PlaybackState:
    is_playing: bool
    device_id: Optional[str]
    device_name: Optional[str]
    current_track: Optional[TrackItem]
    progress_ms: int


@dataclass(frozen=True, slots=True)
class QueueState:
    currently_playing: Optional[TrackItem]
    upcoming_tracks: tuple[TrackItem, ...]


class SpotifyPlaybackClient:
    """
    Spotipy OAuth 2.0 wrapper with explicit HTTP 429 Retry-After backoff,
    playlist mood matching, and live queue management.
    """

    def __init__(
        self,
        client_id: str,
        client_secret: str,
        redirect_uri: str,
        cache_path: str = ".spotify_token_cache",
        max_retries: int = 5,
        base_backoff_seconds: float = 1.5,
        playlist_cache_ttl_seconds: int = 1800,
        library_db: Optional[LibraryCacheDB] = None,
        library_sync_ttl_seconds: int = 21600,
    ) -> None:
        self._max_retries = max_retries
        self._base_backoff = base_backoff_seconds
        self._playlist_cache_ttl = playlist_cache_ttl_seconds
        self._library_db = library_db
        self._library_sync_ttl = library_sync_ttl_seconds

        self._playlist_tracks_cache: dict[str, tuple[float, list[TrackItem]]] = {}
        self._audio_features_cache: dict[str, dict[str, float]] = {}
        self._audio_features_restricted = False
        self._artist_genres_cache: dict[str, tuple[str, ...]] = {}
        self._artists_restricted: bool = False

        auth_manager = SpotifyOAuth(
            client_id=client_id,
            client_secret=client_secret,
            redirect_uri=redirect_uri,
            scope=REQUIRED_SCOPES,
            cache_path=cache_path,
            open_browser=True,
        )
        self._sp = spotipy.Spotify(
            auth_manager=auth_manager,
            retries=0,
            status_retries=0,
            requests_timeout=10,
        )

    def _execute_with_backoff(
        self, operation: str, func: Callable[..., T], *args: Any, **kwargs: Any
    ) -> T:
        attempt = 0
        while True:
            try:
                return func(*args, **kwargs)
            except SpotifyException as exc:
                status = exc.http_status
                is_rate_limited = status == 429
                is_transient_server = status in (500, 502, 503, 504)

                if not (is_rate_limited or is_transient_server) or attempt >= self._max_retries:
                    raise

                headers = exc.headers or {}
                retry_after_raw = headers.get("Retry-After") or headers.get("retry-after")
                if is_rate_limited and retry_after_raw is not None:
                    try:
                        delay = float(retry_after_raw) + random.uniform(0.1, 0.5)
                    except ValueError:
                        delay = self._compute_backoff(attempt)
                else:
                    delay = self._compute_backoff(attempt)

                attempt += 1
                logger.warning(
                    "Spotify API %s returned HTTP %s; backing off %.2fs (attempt %d/%d)",
                    operation,
                    status,
                    delay,
                    attempt,
                    self._max_retries,
                )
                time.sleep(delay)
            except requests.RequestException as exc:
                if attempt >= self._max_retries:
                    raise SpotifyClientError(
                        f"Network failure during Spotify {operation}: {exc}"
                    ) from exc

                delay = self._compute_backoff(attempt)
                attempt += 1
                logger.warning(
                    "Network error on Spotify %s (%s); retrying in %.2fs (attempt %d/%d)",
                    operation,
                    exc,
                    delay,
                    attempt,
                    self._max_retries,
                )
                time.sleep(delay)

    def _compute_backoff(self, attempt: int) -> float:
        return (self._base_backoff * (2**attempt)) + random.uniform(0.0, 0.5)

    def get_playback_state(self) -> Optional[PlaybackState]:
        try:
            raw = self._execute_with_backoff("current_playback", self._sp.current_playback)
        except SpotifyException as exc:
            raise SpotifyClientError(f"Failed to read playback state: {exc}") from exc

        if not raw:
            return None

        device = raw.get("device") or {}
        return PlaybackState(
            is_playing=bool(raw.get("is_playing", False)),
            device_id=device.get("id"),
            device_name=device.get("name"),
            current_track=self._parse_track(raw.get("item")),
            progress_ms=int(raw.get("progress_ms") or 0),
        )

    def get_queue(self) -> QueueState:
        try:
            raw = self._execute_with_backoff("queue", self._sp.queue)
        except SpotifyException as exc:
            raise SpotifyClientError(f"Failed to fetch Spotify queue: {exc}") from exc

        if not raw:
            return QueueState(currently_playing=None, upcoming_tracks=())

        current = self._parse_track(raw.get("currently_playing"))
        upcoming = [
            parsed
            for entry in (raw.get("queue") or [])
            if (parsed := self._parse_track(entry)) is not None
        ]
        return QueueState(currently_playing=current, upcoming_tracks=tuple(upcoming))

    def sync_source_library(self, source_playlist: str) -> int:
        key = source_playlist.strip()
        tracks = self._fetch_source_tracks_from_spotify(key)
        self._playlist_tracks_cache[key] = (time.monotonic(), tracks)

        if self._library_db is None:
            return len(tracks)

        self._library_db.upsert_source_tracks(key, tracks)

        if not self._audio_features_restricted:
            missing_ids = self._library_db.get_track_ids_missing_features(
                [t.track_id for t in tracks]
            )
            if missing_ids:
                missing_tracks = [t for t in tracks if t.track_id in set(missing_ids)]
                self._populate_audio_features(missing_tracks)
                fetched = {
                    tid: self._audio_features_cache[tid]
                    for tid in missing_ids
                    if tid in self._audio_features_cache
                }
                if fetched:
                    self._library_db.upsert_audio_features(fetched)

        if self._audio_features_restricted and not self._artists_restricted:
            self._populate_artist_genres(tracks)
            if not self._artists_restricted:
                genres_by_track_id: dict[str, tuple[str, ...]] = {}
                for t in tracks:
                    genres = tuple(
                        g
                        for aid in t.artist_ids
                        for g in self._artist_genres_cache.get(aid, ())
                    )
                    if genres:
                        genres_by_track_id[t.track_id] = genres
                if genres_by_track_id:
                    self._library_db.upsert_artist_genres(genres_by_track_id)

        return len(tracks)

    def get_playlist_recommendations(
        self,
        source_playlist: str,
        targets: AudioTargets,
        limit: int = 3,
        exclude_track_ids: Optional[set[str]] = None,
    ) -> list[TrackItem]:
        exclude = exclude_track_ids or set()
        key = source_playlist.strip()

        if self._library_db is not None:
            return self._get_recommendations_from_library_db(
                source_key=key,
                targets=targets,
                limit=limit,
                exclude=exclude,
            )

        tracks = self._load_source_tracks(key)

        eligible = [t for t in tracks if t.track_id not in exclude]
        if not eligible and tracks:
            # Playlist is smaller than recent history; allow replay excluding only current/upcoming
            logger.info("All tracks in '%s' were recently queued; allowing rotation.", source_playlist)
            eligible = list(tracks)

        if not eligible:
            return []

        if not self._audio_features_restricted:
            self._populate_audio_features(eligible)

        if not self._audio_features_restricted:
            scored = sorted(
                eligible,
                key=lambda t: self._audio_feature_distance(t.track_id, targets),
            )
        else:
            if not self._artists_restricted:
                self._populate_artist_genres(eligible)

            if not self._artists_restricted:
                scored = sorted(
                    eligible,
                    key=lambda t: self._genre_match_score(t, targets.seed_genres),
                    reverse=True,
                )
            else:
                scored = sorted(
                    eligible,
                    key=lambda t: self._metadata_mood_distance(t, targets),
                )

        # Pick randomly from the top weather-matching pool to keep playback fresh
        pool_size = min(len(scored), max(limit * 4, 12))
        top_pool = list(scored[:pool_size])
        random.shuffle(top_pool)
        return top_pool[:limit]

    def _get_recommendations_from_library_db(
        self,
        source_key: str,
        targets: AudioTargets,
        limit: int,
        exclude: set[str],
    ) -> list[TrackItem]:
        assert self._library_db is not None
        if not self._library_db.is_source_fresh(source_key, self._library_sync_ttl):
            try:
                self.sync_source_library(source_key)
            except (SpotifyClientError, SpotifyException, requests.RequestException) as exc:
                if self._library_db.has_cached_tracks(source_key):
                    logger.warning(
                        "Spotify library sync failed (%s); serving tracks from stale local SQLite cache.",
                        exc,
                    )
                else:
                    if isinstance(exc, SpotifyClientError):
                        raise
                    raise SpotifyClientError(f"Failed to sync source '{source_key}': {exc}") from exc

        cached_rows = self._library_db.get_tracks_for_source(source_key)
        eligible = [(t, params) for t, params in cached_rows if t.track_id not in exclude]
        if not eligible and cached_rows:
            logger.info("All tracks in '%s' were recently queued; allowing rotation.", source_key)
            eligible = list(cached_rows)

        if not eligible:
            return []

        has_features = any(
            params is not None and params.get("has_spotify_features") == 1
            for _, params in eligible
        )
        has_genres = any(
            params is not None and bool(params.get("artist_genres"))
            for _, params in eligible
        )

        if has_features:
            scored_pairs = sorted(
                eligible,
                key=lambda item: self._cached_audio_feature_distance(item[1], targets),
            )
        elif has_genres:
            scored_pairs = sorted(
                eligible,
                key=lambda item: self._cached_genre_match_score(item[1], targets.seed_genres),
                reverse=True,
            )
        else:
            scored_pairs = sorted(
                eligible,
                key=lambda item: self._metadata_mood_distance(item[0], targets),
            )

        scored_tracks = [t for t, _ in scored_pairs]
        pool_size = min(len(scored_tracks), max(limit * 4, 12))
        top_pool = list(scored_tracks[:pool_size])
        random.shuffle(top_pool)
        return top_pool[:limit]

    def _load_source_tracks(self, source_playlist: str) -> list[TrackItem]:
        key = source_playlist.strip()
        now = time.monotonic()
        cached = self._playlist_tracks_cache.get(key)
        if cached and (now - cached[0]) < self._playlist_cache_ttl:
            return cached[1]

        tracks = self._fetch_source_tracks_from_spotify(key)
        self._playlist_tracks_cache[key] = (now, tracks)
        return tracks

    def _fetch_source_tracks_from_spotify(self, key: str) -> list[TrackItem]:
        tracks: list[TrackItem] = []
        if key.lower() == "liked":
            offset = 0
            while offset < 1000:
                raw = self._execute_with_backoff(
                    "saved_tracks",
                    self._sp.current_user_saved_tracks,
                    limit=50,
                    offset=offset,
                )
                items = (raw or {}).get("items") or []
                for entry in items:
                    parsed = self._parse_track((entry or {}).get("track"))
                    if parsed is not None:
                        tracks.append(parsed)
                if not (raw or {}).get("next") or not items:
                    break
                offset += len(items)
        else:
            playlist_id = self._extract_playlist_id(key)
            offset = 0
            while True:
                try:
                    raw = self._execute_with_backoff(
                        "playlist_items",
                        self._sp.playlist_items,
                        playlist_id,
                        fields="items(track(id,uri,name,duration_ms,popularity,type,is_local,artists(id,name))),next",
                        limit=100,
                        offset=offset,
                        additional_types=("track",),
                    )
                except SpotifyException as exc:
                    raise SpotifyClientError(
                        f"Failed to read playlist '{playlist_id}': {exc}"
                    ) from exc

                items = (raw or {}).get("items") or []
                for entry in items:
                    parsed = self._parse_track((entry or {}).get("track"))
                    if parsed is not None:
                        tracks.append(parsed)
                if not (raw or {}).get("next") or not items:
                    break
                offset += len(items)

        logger.info("Loaded %d tracks from source '%s'.", len(tracks), key)
        return tracks

    def _populate_audio_features(self, tracks: list[TrackItem]) -> None:
        missing_ids = [t.track_id for t in tracks if t.track_id not in self._audio_features_cache]
        for i in range(0, len(missing_ids), 100):
            batch = missing_ids[i : i + 100]
            try:
                features_list = self._execute_with_backoff(
                    "audio_features",
                    self._sp.audio_features,
                    batch,
                )
            except SpotifyException as exc:
                if exc.http_status in (403, 404):
                    logger.warning(
                        "Spotify /audio-features returned HTTP %s; using artist-genre matching for playlist tracks.",
                        exc.http_status,
                    )
                    self._audio_features_restricted = True
                    return
                raise SpotifyClientError(f"Failed to fetch audio features: {exc}") from exc

            for feat in features_list or []:
                if feat and feat.get("id"):
                    self._audio_features_cache[feat["id"]] = {
                        "valence": float(feat.get("valence", 0.5)),
                        "energy": float(feat.get("energy", 0.5)),
                        "acousticness": float(feat.get("acousticness", 0.5)),
                        "danceability": float(feat.get("danceability", 0.5)),
                        "tempo": float(feat.get("tempo", 110.0)),
                    }

    def _audio_feature_distance(self, track_id: str, targets: AudioTargets) -> float:
        feat = self._audio_features_cache.get(track_id)
        if not feat:
            return 999.0

        track_tempo_norm = max(0.0, min(1.0, (feat["tempo"] - 60.0) / 115.0))
        target_tempo_norm = max(0.0, min(1.0, (targets.tempo_bpm - 60.0) / 115.0))

        return (
            abs(feat["valence"] - targets.valence) * 1.3
            + abs(feat["energy"] - targets.energy) * 1.2
            + abs(feat["acousticness"] - targets.acousticness) * 1.0
            + abs(feat["danceability"] - targets.danceability) * 0.9
            + abs(track_tempo_norm - target_tempo_norm) * 0.7
        )

    def _populate_artist_genres(self, tracks: list[TrackItem]) -> None:
        if self._artists_restricted:
            return

        missing_artist_ids = list(
            {
                aid
                for t in tracks
                for aid in t.artist_ids
                if aid not in self._artist_genres_cache
            }
        )
        for i in range(0, len(missing_artist_ids), 50):
            batch = missing_artist_ids[i : i + 50]
            try:
                raw = self._execute_with_backoff("artists", self._sp.artists, batch)
            except SpotifyException as exc:
                if exc.http_status in (401, 403, 404):
                    logger.warning(
                        "Spotify /artists returned HTTP %s; falling back to local track-metadata matching.",
                        exc.http_status,
                    )
                    self._artists_restricted = True
                    return
                return
            for artist in (raw or {}).get("artists") or []:
                if artist and artist.get("id"):
                    self._artist_genres_cache[artist["id"]] = tuple(
                        g.lower() for g in (artist.get("genres") or [])
                    )

    @staticmethod
    def _cached_audio_feature_distance(
        params: Optional[dict[str, Any]], targets: AudioTargets
    ) -> float:
        if not params or params.get("has_spotify_features") != 1:
            return 999.0

        tempo = float(params.get("tempo") or 110.0)
        track_tempo_norm = max(0.0, min(1.0, (tempo - 60.0) / 115.0))
        target_tempo_norm = max(0.0, min(1.0, (targets.tempo_bpm - 60.0) / 115.0))

        return (
            abs(float(params.get("valence", 0.5)) - targets.valence) * 1.3
            + abs(float(params.get("energy", 0.5)) - targets.energy) * 1.2
            + abs(float(params.get("acousticness", 0.5)) - targets.acousticness) * 1.0
            + abs(float(params.get("danceability", 0.5)) - targets.danceability) * 0.9
            + abs(track_tempo_norm - target_tempo_norm) * 0.7
        )

    @staticmethod
    def _cached_genre_match_score(
        params: Optional[dict[str, Any]], seed_genres: tuple[str, ...]
    ) -> float:
        if not params or not params.get("artist_genres"):
            return random.uniform(0.0, 0.5)
        artist_genres = " ".join(params["artist_genres"])
        score = sum(1.0 for seed in seed_genres if seed in artist_genres)
        return score + random.uniform(0.0, 0.5)

    @staticmethod
    def _metadata_mood_distance(track: TrackItem, targets: AudioTargets) -> float:
        dur_norm = max(0.0, min(1.0, (track.duration_ms - 120_000) / 240_000))
        pop_norm = max(0.0, min(1.0, track.popularity / 100.0))

        return (
            abs(pop_norm - targets.valence) * 1.1
            + abs(pop_norm - targets.danceability) * 0.9
            + abs((1.0 - dur_norm) - targets.energy) * 1.0
            + abs(dur_norm - targets.acousticness) * 0.8
            + random.uniform(0.0, 0.35)
        )

    def _genre_match_score(self, track: TrackItem, seed_genres: tuple[str, ...]) -> float:
        artist_genres = " ".join(
            g for aid in track.artist_ids for g in self._artist_genres_cache.get(aid, ())
        )
        score = sum(1.0 for seed in seed_genres if seed in artist_genres)
        return score + random.uniform(0.0, 0.5)

    @staticmethod
    def _extract_playlist_id(raw: str) -> str:
        match = _PLAYLIST_URL_RE.search(raw)
        if match:
            return match.group(1)
        return raw.split("?", 1)[0].strip()

    def get_recommendations(
        self,
        targets: AudioTargets,
        limit: int = 10,
        exclude_track_ids: Optional[set[str]] = None,
    ) -> list[TrackItem]:
        exclude = exclude_track_ids or set()
        fetch_limit = min(max(limit * 2, 10), 100)

        try:
            raw = self._execute_with_backoff(
                "recommendations",
                self._sp.recommendations,
                seed_genres=list(targets.seed_genres),
                limit=fetch_limit,
                target_valence=targets.valence,
                target_energy=targets.energy,
                target_acousticness=targets.acousticness,
                target_danceability=targets.danceability,
                target_tempo=targets.tempo_bpm,
            )
            candidates = [
                track
                for item in (raw or {}).get("tracks", [])
                if (track := self._parse_track(item)) is not None and track.track_id not in exclude
            ]
            return candidates[:limit]

        except SpotifyException as exc:
            if exc.http_status in (403, 404):
                logger.warning(
                    "Spotify /recommendations returned HTTP %s. Falling back to genre search.",
                    exc.http_status,
                )
                return self._fallback_genre_search(
                    seed_genres=targets.seed_genres,
                    limit=limit,
                    exclude_track_ids=exclude,
                )
            raise SpotifyClientError(f"Failed to generate recommendations: {exc}") from exc

    def _fallback_genre_search(
        self,
        seed_genres: tuple[str, ...],
        limit: int,
        exclude_track_ids: set[str],
    ) -> list[TrackItem]:
        collected: list[TrackItem] = []
        seen_ids = set(exclude_track_ids)

        for genre in seed_genres:
            if len(collected) >= limit:
                break
            raw = self._execute_with_backoff(
                "search",
                self._sp.search,
                q=f"genre:{genre}",
                type="track",
                limit=min(20, limit * 2),
            )
            items = ((raw or {}).get("tracks") or {}).get("items") or []
            random.shuffle(items)
            for item in items:
                track = self._parse_track(item)
                if track is not None and track.track_id not in seen_ids:
                    collected.append(track)
                    seen_ids.add(track.track_id)
                if len(collected) >= limit:
                    break

        return collected

    def enqueue_track(self, track: TrackItem, device_id: Optional[str] = None) -> None:
        try:
            self._execute_with_backoff(
                "add_to_queue",
                self._sp.add_to_queue,
                uri=track.uri,
                device_id=device_id,
            )
            logger.info("Queued track: %s (%s)", track.display_name, track.uri)
        except SpotifyException as exc:
            raise SpotifyClientError(f"Failed to queue track {track.uri}: {exc}") from exc

    @staticmethod
    def _parse_track(item: Optional[dict[str, Any]]) -> Optional[TrackItem]:
        if not item or item.get("type") != "track" or item.get("is_local"):
            return None

        track_id = item.get("id")
        uri = item.get("uri")
        if not track_id or not uri:
            return None

        artists = tuple(
            str(artist.get("name"))
            for artist in (item.get("artists") or [])
            if artist.get("name")
        )
        artist_ids = tuple(
            str(artist.get("id"))
            for artist in (item.get("artists") or [])
            if artist.get("id")
        )

        popularity_raw = item.get("popularity")
        popularity = int(popularity_raw) if popularity_raw is not None else 50

        return TrackItem(
            uri=str(uri),
            track_id=str(track_id),
            name=str(item.get("name") or "Unknown Track"),
            artists=artists,
            duration_ms=int(item.get("duration_ms") or 0),
            artist_ids=artist_ids,
            popularity=popularity,
        )