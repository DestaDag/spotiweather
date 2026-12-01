from __future__ import annotations

import logging
import math
import random
import re
import threading
import time
from dataclasses import dataclass, replace as dataclass_replace
from typing import TYPE_CHECKING, Any, Callable, Optional, TypeVar

import numpy as np
import requests
import spotipy
from spotipy.exceptions import SpotifyException
from spotipy.oauth2 import SpotifyOAuth

from weather_dj.harmonic import (
    CamelotKey,
    camelot_distance,
    compatible_camelot_keys,
    to_camelot,
)
from weather_dj.mapper import AudioTargets
from weather_dj.skip_monitor import LiveSteeringState
from weather_dj.vector_scorer import SonicIslandsModel, VectorScorer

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
_CONTEXT_RESTRICTED_TTL_SECONDS = 30 * 60
_WEATHER_VECTOR_KEYS = (
    "valence",
    "energy",
    "acousticness",
    "danceability",
    "instrumentalness",
    "tempo_norm",
    "cloud_norm",
    "precip_norm",
    "temp_norm",
    "daylight_factor",
)


class SpotifyClientError(RuntimeError):
    """Raised when a Spotify API call fails after exhausting retries."""


def compute_feedback_adjustment(
    feedback_rows: list[dict[str, Any]],
    current_weather_vector: Optional[dict[str, float]],
    now_epoch: float,
    feedback_weight: float,
    skip_cooldown_hours: int,
) -> float:
    """
    Compute a weather-conditioned distance adjustment from historical keep/skip
    feedback. Positive values penalize tracks skipped in similar weather;
    negative values boost tracks kept in similar weather.
    """
    if not feedback_rows or not current_weather_vector or feedback_weight <= 0.0:
        return 0.0

    half_life_sec = 30.0 * 86400.0
    cooldown_sec = skip_cooldown_hours * 3600.0
    weighted_skips = 0.0
    weighted_keeps = 0.0
    in_cooldown = False

    for row in feedback_rows:
        hist_vec = row.get("weather_vector") or {}
        shared_keys = [k for k in current_weather_vector if k in hist_vec]
        if not shared_keys:
            continue
        sq_dist = sum((current_weather_vector[k] - hist_vec[k]) ** 2 for k in shared_keys)
        similarity = math.exp(-sq_dist / 0.35)
        age_sec = max(0.0, now_epoch - float(row.get("created_at", now_epoch)))
        recency = 0.5 ** (age_sec / half_life_sec)
        w = similarity * recency

        outcome = row.get("outcome")
        if outcome == "skip":
            weighted_skips += w
            if cooldown_sec > 0 and age_sec <= cooldown_sec and similarity >= 0.6:
                in_cooldown = True
        elif outcome == "keep":
            weighted_keeps += w

    ratio = (weighted_skips - weighted_keeps) / (weighted_keeps + weighted_skips + 2.0)
    adjustment = ratio * feedback_weight
    if in_cooldown:
        adjustment += max(0.75, feedback_weight * 1.5)
    return adjustment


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
    context_uri: Optional[str] = None
    context_type: Optional[str] = None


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
        feedback_weight: float = 0.45,
        skip_cooldown_hours: int = 24,
        library_zscore_blend: float = 0.60,
        sonic_islands_count: int = 6,
        sonic_island_bonus: float = 0.10,
        skip_audio_sigma: float = 0.22,
        skip_weather_sigma: float = 0.35,
        skip_decay_half_life_hours: float = 72.0,
        live_steering_strength: float = 0.30,
        live_steering_ttl_seconds: int = 1800,
        open_browser: bool = True,
        refresh_token: Optional[str] = None,
    ) -> None:
        self._max_retries = max_retries
        self._base_backoff = base_backoff_seconds
        self._playlist_cache_ttl = playlist_cache_ttl_seconds
        self._library_db = library_db
        self._library_sync_ttl = library_sync_ttl_seconds
        self._feedback_weight = feedback_weight
        self._skip_cooldown_hours = skip_cooldown_hours
        self._library_zscore_blend = library_zscore_blend
        self._sonic_islands_count = sonic_islands_count
        self._sonic_island_bonus = sonic_island_bonus
        self._skip_audio_sigma = skip_audio_sigma
        self._skip_weather_sigma = skip_weather_sigma
        self._skip_decay_half_life_hours = skip_decay_half_life_hours
        self._live_steering_strength = live_steering_strength
        self._live_steering_ttl_seconds = live_steering_ttl_seconds

        self._playlist_tracks_cache: dict[str, tuple[float, list[TrackItem]]] = {}
        self._restricted_context_until: dict[str, float] = {}
        self._library_vector_cache: dict[
            str, tuple[float, list[str], np.ndarray, Optional[SonicIslandsModel]]
        ] = {}
        self.last_active_island: Optional[tuple[str, int, int]] = None
        self._live_steering_state: Optional[LiveSteeringState] = None
        self._audio_features_cache: dict[str, dict[str, Any]] = {}
        self._audio_features_restricted = False
        self._artist_genres_cache: dict[str, tuple[str, ...]] = {}
        self._artists_restricted: bool = False
        self._selected_camelot_cache: dict[str, Optional[CamelotKey]] = {}
        self._lock = threading.RLock()

        auth_manager = SpotifyOAuth(
            client_id=client_id,
            client_secret=client_secret,
            redirect_uri=redirect_uri,
            scope=REQUIRED_SCOPES,
            cache_path=cache_path,
            open_browser=open_browser,
        )
        self._auth_manager = auth_manager
        cached_token = auth_manager.cache_handler.get_cached_token()
        if refresh_token and (
            cached_token is None or not cached_token.get("access_token")
        ):
            try:
                auth_manager.refresh_access_token(refresh_token)
            except Exception as exc:
                raise SpotifyClientError(
                    "Failed to refresh Spotify access token using SPOTIFY_REFRESH_TOKEN."
                ) from exc
        elif not open_browser and not refresh_token:
            try:
                valid_cached_token = auth_manager.validate_token(cached_token)
            except Exception as exc:
                raise SpotifyClientError(
                    "SPOTIFY_REFRESH_TOKEN is required when SPOTIFY_OPEN_BROWSER=false"
                ) from exc
            if not valid_cached_token or not valid_cached_token.get("access_token"):
                raise SpotifyClientError(
                    "SPOTIFY_REFRESH_TOKEN is required when SPOTIFY_OPEN_BROWSER=false"
                )
        self._sp = spotipy.Spotify(
            auth_manager=auth_manager,
            retries=0,
            status_retries=0,
            requests_timeout=10,
        )

    def export_refresh_token(self) -> Optional[str]:
        token_info = self._auth_manager.cache_handler.get_cached_token()
        if token_info is None or not token_info.get("refresh_token"):
            token_info = self._auth_manager.get_access_token(as_dict=True)
        if token_info is None:
            return None
        refresh_token = token_info.get("refresh_token")
        return str(refresh_token) if refresh_token else None

    def set_live_steering_state(self, state: LiveSteeringState) -> None:
        self._live_steering_state = state

    def _execute_with_backoff(
        self, operation: str, func: Callable[..., T], *args: Any, **kwargs: Any
    ) -> T:
        attempt = 0
        while True:
            try:
                with self._lock:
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
            context_uri=(raw.get("context") or {}).get("uri"),
            context_type=(raw.get("context") or {}).get("type"),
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

    def load_context_pool(self, context_uri: str) -> tuple[list[TrackItem], bool]:
        if not context_uri or ":collection" in context_uri.lower():
            return [], False

        if context_uri.startswith("spotify:album:"):
            cached = self._playlist_tracks_cache.get(context_uri)
            if cached and time.monotonic() - cached[0] < self._playlist_cache_ttl:
                return list(cached[1]), True
            if (
                self._library_db is not None
                and self._library_db.is_source_fresh(
                    context_uri, self._library_sync_ttl
                )
            ):
                cached_tracks = self._get_harvested_context_tracks(context_uri)
                if cached_tracks:
                    self._playlist_tracks_cache[context_uri] = (
                        time.monotonic(),
                        cached_tracks,
                    )
                    return cached_tracks, True
            album_id = context_uri.split(":", 2)[2].split("?", 1)[0]
            tracks = self._fetch_album_tracks(album_id)
            self._playlist_tracks_cache[context_uri] = (time.monotonic(), tracks)
            if self._library_db is not None and tracks:
                self._library_db.append_context_tracks(context_uri, tracks)
            return tracks, True

        if not context_uri.startswith("spotify:playlist:"):
            return [], False

        cached_context = self._playlist_tracks_cache.get(context_uri)
        if (
            cached_context
            and time.monotonic() - cached_context[0] < self._playlist_cache_ttl
        ):
            return list(cached_context[1]), True

        restricted_until = self._restricted_context_until.get(context_uri, 0.0)
        if restricted_until > time.time():
            return self._get_harvested_context_tracks(context_uri), False
        self._restricted_context_until.pop(context_uri, None)

        playlist_id = context_uri.split(":", 2)[2].split("?", 1)[0]
        try:
            tracks = self._load_source_tracks(playlist_id)
        except SpotifyClientError as exc:
            cause = exc.__cause__
            if not isinstance(cause, SpotifyException) or cause.http_status not in (403, 404):
                raise
            tracks = []

        if not tracks:
            self._restrict_context_playlist(context_uri)
            return self._get_harvested_context_tracks(context_uri), False

        self._playlist_tracks_cache[context_uri] = (time.monotonic(), tracks)
        if self._library_db is not None:
            self._library_db.append_context_tracks(context_uri, tracks)
        return list(tracks), True

    def _restrict_context_playlist(self, context_uri: str) -> None:
        self._restricted_context_until[context_uri] = (
            time.time() + _CONTEXT_RESTRICTED_TTL_SECONDS
        )
        logger.info(
            "Context playlist '%s' is Spotify-restricted; using live-queue harvesting + vibe mirroring",
            context_uri,
        )

    def _get_harvested_context_tracks(self, context_uri: str) -> list[TrackItem]:
        if self._library_db is None:
            return []
        return [
            track for track, _ in self._library_db.get_tracks_for_source(context_uri)
        ]

    def _fetch_album_tracks(self, album_id: str) -> list[TrackItem]:
        tracks: list[TrackItem] = []
        offset = 0
        while True:
            try:
                raw = self._execute_with_backoff(
                    "album_tracks",
                    self._sp.album_tracks,
                    album_id,
                    limit=50,
                    offset=offset,
                )
            except SpotifyException as exc:
                raise SpotifyClientError(
                    f"Failed to read album '{album_id}': {exc}"
                ) from exc

            items = (raw or {}).get("items") or []
            for item in items:
                parsed = self._parse_track({**item, "type": item.get("type") or "track"})
                if parsed is not None:
                    tracks.append(parsed)
            if not (raw or {}).get("next") or not items:
                break
            offset += len(items)

        return tracks

    def compute_context_vibe_centroid(
        self, tracks: list[TrackItem]
    ) -> Optional[np.ndarray]:
        unique_tracks = list({track.track_id: track for track in tracks}.values())[:20]
        if not unique_tracks:
            return None
        if not self._audio_features_restricted:
            self._populate_audio_features(unique_tracks)
        fetched_features: dict[str, dict[str, Any]] = {}
        vectors: list[np.ndarray] = []
        for track in unique_tracks:
            features = self._audio_features_cache.get(track.track_id)
            if features is not None and features.get("has_spotify_features") is None:
                features = {**features, "has_spotify_features": True}
                self._audio_features_cache[track.track_id] = features
            if features is not None and features.get("has_spotify_features"):
                fetched_features[track.track_id] = features
            elif features is None and self._library_db is not None:
                features = self._library_db.get_audio_params_for_track(track.track_id)
            vectors.append(VectorScorer.build_audio_vector(track, features))
        if self._library_db is not None:
            if fetched_features:
                self._library_db.upsert_audio_features(fetched_features)
        return np.mean(np.stack(vectors), axis=0)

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
        self._library_vector_cache.pop(key, None)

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
        anchor_track_id: Optional[str] = None,
        strict_harmonic: bool = True,
        current_weather_vector: Optional[dict[str, float]] = None,
        target_vector_override: Optional[np.ndarray] = None,
    ) -> list[TrackItem]:
        exclude = exclude_track_ids or set()
        key = source_playlist.strip()
        self.last_active_island = None
        if target_vector_override is None:
            targets = self._apply_live_steering(targets, current_weather_vector)
        else:
            targets = self._targets_with_vector(targets, target_vector_override)

        if self._library_db is not None:
            return self._get_recommendations_from_library_db(
                source_key=key,
                targets=targets,
                limit=limit,
                exclude=exclude,
                anchor_track_id=anchor_track_id,
                strict_harmonic=strict_harmonic,
                current_weather_vector=current_weather_vector,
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
            pairs = [(t, self._audio_features_cache.get(t.track_id)) for t in eligible]
            return self._select_harmonic_batch(
                eligible_pairs=pairs,
                targets=targets,
                limit=limit,
                anchor_track_id=anchor_track_id,
                strict_harmonic=strict_harmonic,
                scoring_mode="features",
                current_weather_vector=current_weather_vector,
            )

        if not self._artists_restricted:
            self._populate_artist_genres(eligible)

        if not self._artists_restricted:
            pairs = [
                (
                    t,
                    {
                        "artist_genres": tuple(
                            g
                            for aid in t.artist_ids
                            for g in self._artist_genres_cache.get(aid, ())
                        )
                    },
                )
                for t in eligible
            ]
            return self._select_harmonic_batch(
                eligible_pairs=pairs,
                targets=targets,
                limit=limit,
                anchor_track_id=anchor_track_id,
                strict_harmonic=strict_harmonic,
                scoring_mode="genres",
                current_weather_vector=current_weather_vector,
            )

        pairs = [(t, None) for t in eligible]
        return self._select_harmonic_batch(
            eligible_pairs=pairs,
            targets=targets,
            limit=limit,
            anchor_track_id=anchor_track_id,
            strict_harmonic=strict_harmonic,
            scoring_mode="metadata",
            current_weather_vector=current_weather_vector,
        )

    def get_recommendations_from_tracks(
        self,
        tracks: list[TrackItem],
        targets: AudioTargets,
        limit: int,
        exclude_track_ids: Optional[set[str]] = None,
        anchor_track_id: Optional[str] = None,
        current_weather_vector: Optional[dict[str, float]] = None,
        target_vector_override: Optional[np.ndarray] = None,
    ) -> list[TrackItem]:
        if limit <= 0:
            return []
        if target_vector_override is not None:
            targets = self._targets_with_vector(targets, target_vector_override)
        exclude = exclude_track_ids or set()
        eligible = [track for track in tracks if track.track_id not in exclude]
        if not eligible:
            return []

        if not self._audio_features_restricted:
            self._populate_audio_features(eligible)
        pairs = []
        for track in eligible:
            features = self._audio_features_cache.get(track.track_id)
            if features is not None and features.get("has_spotify_features") is None:
                features = {**features, "has_spotify_features": True}
                self._audio_features_cache[track.track_id] = features
            if features is None and self._library_db is not None:
                features = self._library_db.get_audio_params_for_track(track.track_id)
            pairs.append((track, features))

        if any(params and params.get("has_spotify_features") for _, params in pairs):
            scoring_mode = "features"
        elif not self._artists_restricted:
            self._populate_artist_genres(eligible)
            pairs = [
                (
                    track,
                    {
                        "artist_genres": tuple(
                            genre
                            for artist_id in track.artist_ids
                            for genre in self._artist_genres_cache.get(artist_id, ())
                        )
                    },
                )
                for track, _ in pairs
            ]
            scoring_mode = (
                "genres"
                if any(params["artist_genres"] for _, params in pairs)
                else "metadata"
            )
        else:
            scoring_mode = "metadata"

        return self._select_harmonic_batch(
            eligible_pairs=pairs,
            targets=targets,
            limit=min(limit, len(pairs)),
            anchor_track_id=anchor_track_id,
            strict_harmonic=True,
            scoring_mode=scoring_mode,
            current_weather_vector=current_weather_vector,
        )

    def _get_recommendations_from_library_db(
        self,
        source_key: str,
        targets: AudioTargets,
        limit: int,
        exclude: set[str],
        anchor_track_id: Optional[str] = None,
        strict_harmonic: bool = True,
        current_weather_vector: Optional[dict[str, float]] = None,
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

        scoring_mode = "features" if has_features else ("genres" if has_genres else "metadata")
        spatial_scores, active_island = self._score_cached_library(
            source_key,
            cached_rows,
            eligible,
            targets,
            current_weather_vector,
        )
        self.last_active_island = active_island
        return self._select_harmonic_batch(
            eligible_pairs=eligible,
            targets=targets,
            limit=limit,
            anchor_track_id=anchor_track_id,
            strict_harmonic=strict_harmonic,
            scoring_mode=scoring_mode,
            current_weather_vector=current_weather_vector,
            spatial_scores=spatial_scores,
        )

    def _apply_live_steering(
        self,
        targets: AudioTargets,
        current_weather_vector: Optional[dict[str, float]],
    ) -> AudioTargets:
        if self._live_steering_state is None or not current_weather_vector:
            return targets
        base = VectorScorer.build_target_vector(targets)
        weather = np.array(
            [current_weather_vector.get(key, 0.5) for key in _WEATHER_VECTOR_KEYS],
            dtype=np.float64,
        )
        effective, alpha = self._live_steering_state.effective_target(
            base,
            weather,
            time.time(),
            self._live_steering_strength,
            self._live_steering_ttl_seconds,
            self._skip_weather_sigma,
        )
        if alpha <= 0.0:
            return targets
        return dataclass_replace(
            targets,
            valence=float(np.clip(effective[0], 0.0, 1.0)),
            energy=float(np.clip(effective[1], 0.0, 1.0)),
            acousticness=float(np.clip(effective[2], 0.0, 1.0)),
            danceability=float(np.clip(effective[3], 0.0, 1.0)),
            instrumentalness=float(np.clip(effective[4], 0.0, 1.0)),
            tempo_bpm=float(np.clip(effective[5], 0.0, 1.0) * 115.0 + 60.0),
        )

    def _score_cached_library(
        self,
        source_key: str,
        cached_rows: list[tuple[TrackItem, Optional[dict[str, Any]]]],
        eligible_rows: list[tuple[TrackItem, Optional[dict[str, Any]]]],
        targets: AudioTargets,
        current_weather_vector: Optional[dict[str, float]],
    ) -> tuple[dict[str, float], Optional[tuple[str, int, int]]]:
        if not cached_rows:
            return {}, None
        if self._library_db is None:
            return {}, None

        synced_at = self._library_db.get_source_sync_timestamp(source_key) or 0.0
        cached = self._library_vector_cache.get(source_key)
        if cached is None or cached[0] != synced_at:
            library_ids = [track.track_id for track, _ in cached_rows]
            matrix = np.stack(
                [
                    VectorScorer.build_audio_vector(track, params)
                    for track, params in cached_rows
                ]
            )
            library_z, _, _ = VectorScorer.standardize_library(matrix)
            model = VectorScorer.fit_sonic_islands(
                library_z, self._sonic_islands_count, max_iter=50, seed=42
            )
            cached = (synced_at, library_ids, matrix, model)
            self._library_vector_cache[source_key] = cached

        _, library_ids, library_matrix, model = cached
        index_by_id = {track_id: index for index, track_id in enumerate(library_ids)}
        candidate_indices = [
            index_by_id[track.track_id]
            for track, _ in eligible_rows
            if track.track_id in index_by_id
        ]
        if not candidate_indices:
            return {}, None
        candidate_rows = [row for row in eligible_rows if row[0].track_id in index_by_id]
        candidate_matrix = library_matrix[candidate_indices]
        target = VectorScorer.build_target_vector(targets)
        current_weather = np.array(
            [current_weather_vector.get(key, 0.5) for key in _WEATHER_VECTOR_KEYS]
            if current_weather_vector
            else [0.5] * len(_WEATHER_VECTOR_KEYS),
            dtype=np.float64,
        )
        now = time.time()
        skip_events = self._library_db.get_active_spatial_skips(
            now, self._skip_decay_half_life_hours
        )
        resonance_events = self._library_db.get_active_spatial_resonances(
            now, self._skip_decay_half_life_hours
        )
        candidate_labels = model.labels[candidate_indices] if model is not None else None
        scores = VectorScorer.score_candidates(
            candidate_matrix=candidate_matrix,
            target_vector=target,
            current_weather_vec=current_weather,
            skip_events=skip_events,
            now_epoch=now,
            audio_sigma=self._skip_audio_sigma,
            weather_sigma=self._skip_weather_sigma,
            half_life_hours=self._skip_decay_half_life_hours,
            resonance_events=resonance_events,
            library_matrix=library_matrix,
            library_zscore_blend=self._library_zscore_blend,
            sonic_islands_model=model,
            sonic_island_bonus=self._sonic_island_bonus,
            candidate_island_labels=candidate_labels,
        )
        spatial_scores = {
            track.track_id: float(score)
            for (track, _), score in zip(candidate_rows, scores)
        }

        active_island = None
        if model is not None:
            target_z = (target - 0.5) / 0.22
            active_index = VectorScorer.active_island(model, target_z)
            active_island = (
                model.island_names[active_index],
                int(np.count_nonzero(model.labels == active_index)),
                len(model.labels),
            )
        return spatial_scores, active_island

    def get_track_audio_vector(self, track: TrackItem) -> np.ndarray:
        features = self._audio_features_cache.get(track.track_id)
        if features is None and self._library_db is not None:
            features = self._library_db.get_audio_params_for_track(track.track_id)
        if features is None and not self._audio_features_restricted:
            self._populate_audio_features([track])
            features = self._audio_features_cache.get(track.track_id)
        if features is not None and features.get("has_spotify_features") is None:
            features = {**features, "has_spotify_features": True}
            self._audio_features_cache[track.track_id] = features
        if features is not None and self._library_db is not None:
            if features.get("has_spotify_features"):
                self._library_db.upsert_audio_features({track.track_id: features})
            self._library_vector_cache.clear()
        return VectorScorer.build_audio_vector(track, features)

    def get_audio_vector_for_track(self, track: TrackItem) -> np.ndarray:
        return self.get_track_audio_vector(track)

    @staticmethod
    def _targets_with_vector(targets: AudioTargets, vector: np.ndarray) -> AudioTargets:
        target = np.asarray(vector, dtype=np.float64)
        if target.shape != (6,) or not np.all(np.isfinite(target)):
            raise ValueError("target_vector_override must be a finite vector with shape (6,)")
        target = np.clip(target, 0.0, 1.0)
        return dataclass_replace(
            targets,
            valence=float(target[0]),
            energy=float(target[1]),
            acousticness=float(target[2]),
            danceability=float(target[3]),
            instrumentalness=float(target[4]),
            tempo_bpm=float(target[5] * 115.0 + 60.0),
        )

    def _resolve_camelot_for_track(self, track_id: Optional[str]) -> Optional[CamelotKey]:
        if not track_id:
            return None
        cached_feat = self._audio_features_cache.get(track_id)
        if cached_feat is not None:
            return to_camelot(cached_feat.get("key"), cached_feat.get("mode"))
        if self._library_db is not None:
            db_params = self._library_db.get_audio_params_for_track(track_id)
            if db_params is not None:
                return to_camelot(db_params.get("key"), db_params.get("mode"))
        if not self._audio_features_restricted:
            try:
                dummy = TrackItem(
                    uri=f"spotify:track:{track_id}",
                    track_id=track_id,
                    name="",
                    artists=(),
                    duration_ms=0,
                )
                self._populate_audio_features([dummy])
                fetched = self._audio_features_cache.get(track_id)
                if fetched is not None:
                    return to_camelot(fetched.get("key"), fetched.get("mode"))
            except SpotifyClientError:
                return None
        return None

    def _select_harmonic_batch(
        self,
        eligible_pairs: list[tuple[TrackItem, Optional[dict[str, Any]]]],
        targets: AudioTargets,
        limit: int,
        anchor_track_id: Optional[str],
        strict_harmonic: bool,
        scoring_mode: str,
        current_weather_vector: Optional[dict[str, float]] = None,
        spatial_scores: Optional[dict[str, float]] = None,
    ) -> list[TrackItem]:
        anchor_camelot = self._resolve_camelot_for_track(anchor_track_id)
        remaining = list(eligible_pairs)
        selected: list[TrackItem] = []

        now_epoch = time.time()
        feedback_by_track: dict[str, list[dict[str, Any]]] = {}
        if self._library_db is not None and current_weather_vector:
            feedback_by_track = self._library_db.get_feedback_for_tracks(
                [t.track_id for t, _ in remaining]
            )

        def _score_candidate(
            track: TrackItem,
            params: Optional[dict[str, Any]],
            current_anchor: Optional[CamelotKey],
        ) -> float:
            if scoring_mode == "features":
                base = (
                    self._cached_audio_feature_distance(params, targets)
                    if params is not None
                    else 999.0
                )
            elif scoring_mode == "genres":
                base = -self._cached_genre_match_score(params, targets.seed_genres)
            else:
                base = self._metadata_mood_distance(track, targets)

            mode_adj = 0.0
            if targets.preferred_mode is not None and params is not None:
                cand_mode = params.get("mode")
                if cand_mode in (0, 1):
                    if cand_mode == targets.preferred_mode:
                        mode_adj = -0.65 * targets.mode_bias_strength
                    else:
                        mode_adj = 0.45 * targets.mode_bias_strength

            harm_penalty = 0.0
            if current_anchor is not None and not strict_harmonic and params is not None:
                cand_camelot = to_camelot(params.get("key"), params.get("mode"))
                if cand_camelot is not None:
                    harm_penalty = 0.25 * camelot_distance(current_anchor, cand_camelot)

            feedback_adj = compute_feedback_adjustment(
                feedback_by_track.get(track.track_id, []),
                current_weather_vector,
                now_epoch,
                self._feedback_weight,
                self._skip_cooldown_hours,
            )

            spatial_adjustment = -1.5 * (spatial_scores or {}).get(track.track_id, 0.0)
            return (
                base
                + mode_adj
                + harm_penalty
                + feedback_adj
                + spatial_adjustment
                + random.uniform(0.0, 0.08)
            )

        for _ in range(min(limit, len(remaining))):
            pool = remaining
            if anchor_camelot is not None:
                compat = compatible_camelot_keys(anchor_camelot)
                strict_pool = [
                    (t, p)
                    for t, p in remaining
                    if p is not None
                    and (ck := to_camelot(p.get("key"), p.get("mode"))) is not None
                    and ck in compat
                ]
                if strict_pool:
                    pool = strict_pool
                elif strict_harmonic:
                    with_keys = [
                        (t, p, ck)
                        for t, p in remaining
                        if p is not None
                        and (ck := to_camelot(p.get("key"), p.get("mode"))) is not None
                    ]
                    if with_keys:
                        min_dist = min(camelot_distance(anchor_camelot, ck) for _, _, ck in with_keys)
                        logger.debug(
                            "No strict Camelot candidates for anchor %s; widening to distance %d.",
                            anchor_camelot.code,
                            min_dist,
                        )
                        pool = [(t, p) for t, p, ck in with_keys if camelot_distance(anchor_camelot, ck) == min_dist]
                    else:
                        logger.debug(
                            "No Camelot key metadata available for remaining candidates; using full pool."
                        )

            best_track, best_params = min(
                pool,
                key=lambda item: _score_candidate(item[0], item[1], anchor_camelot),
            )
            remaining.remove((best_track, best_params))
            selected.append(best_track)

            picked_camelot = (
                to_camelot(best_params.get("key"), best_params.get("mode"))
                if best_params is not None
                else None
            )
            self._selected_camelot_cache[best_track.track_id] = picked_camelot
            logger.debug(
                "Harmonic selection: %s [%s] (anchor %s -> %s)",
                best_track.display_name,
                picked_camelot.code if picked_camelot else "unknown",
                anchor_camelot.code if anchor_camelot else "none",
                (picked_camelot or anchor_camelot).code if (picked_camelot or anchor_camelot) else "none",
            )
            if picked_camelot is not None:
                anchor_camelot = picked_camelot

        return selected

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
                        "instrumentalness": float(feat.get("instrumentalness", 0.25)),
                        "key": int(feat["key"]) if feat.get("key") is not None else None,
                        "mode": int(feat["mode"]) if feat.get("mode") is not None else None,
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
            + abs(feat.get("instrumentalness", 0.25) - targets.instrumentalness) * 1.1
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
            + abs(float(params.get("instrumentalness") or 0.25) - targets.instrumentalness) * 1.1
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
        target_tempo_norm = max(0.0, min(1.0, (targets.tempo_bpm - 60.0) / 115.0))

        # Higher instrumentalness & slower tempo favor longer, deeper (lower-popularity) cuts;
        # higher energy/tempo/danceability favor brisker, more upbeat tracks.
        return (
            abs(pop_norm - targets.valence) * 1.0
            + abs(pop_norm - targets.danceability) * 0.8
            + abs((1.0 - pop_norm) - targets.instrumentalness) * 0.9
            + abs((1.0 - dur_norm) - targets.energy) * 0.9
            + abs((1.0 - dur_norm) - target_tempo_norm) * 0.7
            + abs(dur_norm - targets.acousticness) * 0.7
            + abs(dur_norm - targets.instrumentalness) * 0.8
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
        target_vector_override: Optional[np.ndarray] = None,
    ) -> list[TrackItem]:
        if target_vector_override is not None:
            targets = self._targets_with_vector(targets, target_vector_override)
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
                target_instrumentalness=targets.instrumentalness,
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
        camelot = self._selected_camelot_cache.get(track.track_id)
        if camelot is None and track.track_id not in self._selected_camelot_cache:
            camelot = self._resolve_camelot_for_track(track.track_id)
        camelot_label = camelot.code if camelot else "unknown"
        try:
            self._execute_with_backoff(
                "add_to_queue",
                self._sp.add_to_queue,
                uri=track.uri,
                device_id=device_id,
            )
            logger.info("Queued track: %s [%s] (%s)", track.display_name, camelot_label, track.uri)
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