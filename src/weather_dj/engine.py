from __future__ import annotations

import logging
import threading
import time
from collections import deque
from datetime import datetime, timezone
from typing import Any, Optional

import numpy as np

from weather_dj.config import AppConfig
from weather_dj.library_db import LibraryCacheDB, is_gloomy_weather
from weather_dj.mapper import AudioTargets, WeatherAudioMapper, build_weather_vector
from weather_dj.skip_monitor import LiveSteeringState, PlaybackSkipMonitor
from weather_dj.vector_scorer import VectorScorer
from weather_dj.spotify_client import (
    PlaybackState,
    QueueState,
    SpotifyClientError,
    SpotifyPlaybackClient,
    TrackItem,
)
from weather_dj.weather_client import WeatherClient, WeatherServiceError

logger = logging.getLogger(__name__)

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


def detect_manual_queue_additions(
    prev_context_uri: Optional[str],
    curr_context_uri: Optional[str],
    prev_upcoming_ids: list[str],
    curr_upcoming_tracks: tuple[TrackItem, ...] | list[TrackItem],
    daemon_queued_ids: set[str] | deque[str],
) -> list[TrackItem]:
    """Identify user insertions without mistaking a changed playlist tail for them."""
    daemon_ids = set(daemon_queued_ids)
    if curr_context_uri is None:
        return [
            track for track in curr_upcoming_tracks
            if track.track_id not in daemon_ids
        ]
    if not prev_upcoming_ids or curr_context_uri != prev_context_uri:
        return []

    previous_ids = set(prev_upcoming_ids)
    last_surviving_index = max(
        (
            index
            for index, track in enumerate(curr_upcoming_tracks)
            if track.track_id in previous_ids
        ),
        default=-1,
    )
    additions: list[TrackItem] = []
    for index, track in enumerate(curr_upcoming_tracks):
        if track.track_id in daemon_ids or track.track_id in previous_ids:
            continue
        if len(prev_upcoming_ids) < 20 or index < last_surviving_index:
            additions.append(track)
    return additions


class WeatherDJEngine:
    """
    Continuous background daemon that monitors active Spotify playback,
    samples local weather when the upcoming queue drops below threshold,
    and appends mood-matched tracks without interrupting current playback.
    """

    def __init__(
        self,
        config: AppConfig,
        weather_client: WeatherClient,
        mapper: WeatherAudioMapper,
        spotify_client: SpotifyPlaybackClient,
        library_db: Optional[LibraryCacheDB] = None,
    ) -> None:
        self._config = config
        self._weather_client = weather_client
        self._mapper = mapper
        self._spotify_client = spotify_client
        self._library_db = library_db
        self._pause_lock = threading.Lock()
        self._paused = False
        self._status_lock = threading.Lock()
        self._latest_weather: Optional[dict[str, Any]] = None
        self._latest_profile: Optional[str] = None
        self._live_steering = LiveSteeringState()
        self._resonance_monitor = PlaybackSkipMonitor(
            spotify_client,
            library_db,
            config,
            VectorScorer,
            self._live_steering,
            is_paused=self.is_paused,
        )
        if hasattr(self._spotify_client, "set_live_steering_state"):
            self._spotify_client.set_live_steering_state(self._live_steering)
        self._stop_event = threading.Event()
        self._recently_queued_ids: deque[str] = deque(maxlen=config.recent_history_limit)
        if self._library_db is not None:
            recent = self._library_db.get_recently_queued_ids(config.recent_history_limit)
            self._recently_queued_ids.extend(reversed(recent))
        self._prev_context_uri: Optional[str] = None
        self._prev_upcoming_ids: list[str] = []
        self._user_queued_ids: set[str] = set()
        self._user_queued_vectors: dict[str, np.ndarray] = {}
        self._last_idle_reason: Optional[str] = None
        self._observed_track_id: Optional[str] = None
        self._observed_track_name: str = ""
        self._observed_first_seen_at: Optional[float] = None
        self._observed_first_progress_ms: int = 0
        self._observed_last_progress_ms: int = 0
        self._observed_duration_ms: int = 0
        self._observed_feedback_logged: bool = False
        self._last_weather_vector: Optional[dict[str, float]] = None
        self._previous_upcoming_head: Optional[TrackItem] = None
        self._last_poll_at: Optional[float] = None
        self._vector_cache: dict[str, tuple[int, np.ndarray]] = {}

    def get_current_weather_vector(self) -> np.ndarray:
        weather = self._weather_client.get_current_weather()
        return VectorScorer.build_weather_state_vector(weather)

    def stop(self) -> None:
        logger.info("Shutdown signal received; stopping WeatherDJEngine.")
        self._stop_event.set()

    def set_paused(self, paused: bool) -> None:
        with self._pause_lock:
            changed = self._paused != paused
            self._paused = paused
        if changed:
            logger.info("WeatherDJEngine %s.", "paused" if paused else "resumed")

    def is_paused(self) -> bool:
        with self._pause_lock:
            return self._paused

    def get_status_snapshot(self) -> dict[str, Any]:
        with self._status_lock:
            latest_weather = (
                dict(self._latest_weather) if self._latest_weather is not None else None
            )
            latest_profile = self._latest_profile
        paused = self.is_paused()
        return {
            "status": "PAUSED" if paused else "ACTIVE",
            "paused": paused,
            "latest_weather": latest_weather,
            "latest_profile": latest_profile,
        }

    def _process_playback_feedback(
        self,
        playback: Optional[PlaybackState],
        queue_state: Optional[QueueState],
        now_mono: float,
    ) -> None:
        if self._library_db is None:
            return

        skip_threshold_ms = self._config.skip_threshold_seconds * 1000
        poll_interval_ms = self._config.poll_interval_seconds * 1000
        current_track = playback.current_track if playback is not None else None
        current_track_id = current_track.track_id if current_track is not None else None
        previous_queue_head_id = (
            self._previous_upcoming_head.track_id
            if self._previous_upcoming_head is not None
            else None
        )
        self._resonance_monitor.observe_playback(
            playback,
            set(self._recently_queued_ids),
            previous_queue_head_id,
            self._last_weather_vector,
        )

        # Case B: Observed track changed before keep was logged
        if self._observed_track_id is not None and current_track_id != self._observed_track_id:
            if not self._observed_feedback_logged:
                ended_naturally = (
                    self._observed_duration_ms > 0
                    and (self._observed_duration_ms - self._observed_last_progress_ms)
                    <= (poll_interval_ms + 5000)
                )
                if not ended_naturally:
                    elapsed_wall_ms = (
                        int((now_mono - self._observed_first_seen_at) * 1000)
                        if self._observed_first_seen_at is not None
                        else 0
                    )
                    estimated_played_ms = max(
                        self._observed_last_progress_ms,
                        self._observed_first_progress_ms + elapsed_wall_ms,
                    )
                    if estimated_played_ms < skip_threshold_ms and (
                        self._observed_duration_ms == 0
                        or self._observed_duration_ms > skip_threshold_ms + 5000
                    ):
                        ctx = self._library_db.get_queued_context(self._observed_track_id)
                        if ctx is not None:
                            mood_profile, weather_vector = ctx
                            self._library_db.record_feedback(
                                self._observed_track_id,
                                "skip",
                                estimated_played_ms,
                                mood_profile,
                                weather_vector,
                            )
                            logger.info(
                                "Recorded SKIP feedback: track=%s, played_ms=%d, mood_profile=%s",
                                self._observed_track_name or self._observed_track_id,
                                estimated_played_ms,
                                mood_profile,
                            )

        # Case C: Ultra-fast skip of previous upcoming_tracks[0] between polls
        if (
            self._previous_upcoming_head is not None
            and queue_state is not None
            and self._last_poll_at is not None
        ):
            head = self._previous_upcoming_head
            upcoming_ids = {t.track_id for t in queue_state.upcoming_tracks}
            elapsed_since_last_poll_ms = int((now_mono - self._last_poll_at) * 1000)
            if (
                head.track_id != current_track_id
                and head.track_id not in upcoming_ids
                and elapsed_since_last_poll_ms < skip_threshold_ms + 5000
                and (head.duration_ms == 0 or head.duration_ms > skip_threshold_ms + 10000)
            ):
                ctx = self._library_db.get_queued_context(head.track_id)
                if ctx is not None:
                    mood_profile, weather_vector = ctx
                    self._library_db.record_feedback(
                        head.track_id,
                        "skip",
                        elapsed_since_last_poll_ms,
                        mood_profile,
                        weather_vector,
                    )
                    logger.info(
                        "Recorded SKIP feedback (fast-skip): track=%s, played_ms=%d, mood_profile=%s",
                        head.display_name,
                        elapsed_since_last_poll_ms,
                        mood_profile,
                    )

        # Case A: Update active track observation and record KEEP once threshold reached
        if playback is not None and current_track is not None:
            if current_track.track_id != self._observed_track_id:
                self._observed_track_id = current_track.track_id
                self._observed_track_name = current_track.display_name
                self._observed_first_seen_at = now_mono
                self._observed_first_progress_ms = playback.progress_ms
                self._observed_last_progress_ms = playback.progress_ms
                self._observed_duration_ms = current_track.duration_ms
                self._observed_feedback_logged = False
            else:
                self._observed_last_progress_ms = max(
                    self._observed_last_progress_ms, playback.progress_ms
                )

            if (
                playback.is_playing
                and not self._observed_feedback_logged
                and playback.progress_ms >= skip_threshold_ms
            ):
                ctx = self._library_db.get_queued_context(current_track.track_id)
                if ctx is not None:
                    mood_profile, weather_vector = ctx
                    self._library_db.record_feedback(
                        current_track.track_id,
                        "keep",
                        playback.progress_ms,
                        mood_profile,
                        weather_vector,
                    )
                    self._observed_feedback_logged = True
                    logger.info(
                        "Recorded KEEP feedback: track=%s, played_ms=%d, mood_profile=%s",
                        current_track.display_name,
                        playback.progress_ms,
                        mood_profile,
                    )
        else:
            self._observed_track_id = None
            self._observed_track_name = ""
            self._observed_feedback_logged = False

        if queue_state is not None:
            self._previous_upcoming_head = (
                queue_state.upcoming_tracks[0] if queue_state.upcoming_tracks else None
            )
        self._last_poll_at = now_mono

    def _log_idle_once(self, reason_key: str, message: str, *args: object) -> None:
        if self._last_idle_reason != reason_key:
            logger.info(message, *args)
            self._last_idle_reason = reason_key
        else:
            logger.debug(message, *args)

    def _record_manual_queue_additions(
        self,
        tracks: list[TrackItem],
        weather_vector: dict[str, float],
    ) -> None:
        if not tracks or self.is_paused():
            return
        weather_array = np.array(
            [weather_vector.get(key, 0.5) for key in _WEATHER_VECTOR_KEYS],
            dtype=np.float64,
        )
        audio_vectors: list[np.ndarray] = []
        for track in tracks:
            if self.is_paused():
                return
            logger.info(
                "Detected manual queue addition: '%s' — adapting mood & anchor.",
                track.display_name,
            )
            audio = self._spotify_client.get_track_audio_vector(track)
            audio_vectors.append(audio)
            self._user_queued_ids.add(track.track_id)
            self._user_queued_vectors[track.track_id] = audio
            if self._library_db is not None:
                self._library_db.record_spatial_resonance(
                    track.track_id,
                    "manual_queue",
                    audio.tolist(),
                    weather_array.tolist(),
                    self._config.manual_queue_resonance_weight,
                )
        centroid = np.mean(np.stack(audio_vectors), axis=0)
        self._live_steering.activate(centroid, weather_array)

    def _build_adapted_target_vector(
        self,
        targets: AudioTargets,
        playback: PlaybackState,
        weather_vector: dict[str, float],
        context_vibe: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        target = VectorScorer.build_target_vector(targets)
        if playback.current_track is not None and not self.is_paused():
            current_audio = self._spotify_client.get_track_audio_vector(playback.current_track)
            weight = self._config.current_track_steering_weight
            target = (1.0 - weight) * target + weight * current_audio
        if context_vibe is not None:
            weight = float(np.clip(self._config.context_vibe_steering_weight, 0.0, 0.80))
            target = (1.0 - weight) * target + weight * context_vibe
        weather = np.array(
            [weather_vector.get(key, 0.5) for key in _WEATHER_VECTOR_KEYS],
            dtype=np.float64,
        )
        target, _ = self._live_steering.effective_target(
            target,
            weather,
            time.time(),
            max(
                self._config.manual_queue_steering_weight,
                self._config.live_steering_strength,
            ),
            self._config.live_steering_ttl_seconds,
            self._config.skip_weather_sigma,
        )
        return np.clip(target, 0.0, 1.0)

    def _active_context_uri(self, playback: PlaybackState) -> Optional[str]:
        context_uri = playback.context_uri
        if (
            not self._config.context_follow_enabled
            or not context_uri
            or (playback.context_type or "").lower() == "collection"
            or ":collection" in context_uri.lower()
            or (
                "37i9dQZF" in context_uri
                and not self._config.context_harvest_enabled
            )
        ):
            return None
        source = self._config.spotify_source_playlist_id
        if source:
            source = source.strip()
            source_id = source.rsplit("/", 1)[-1].split("?", 1)[0]
            context_id = context_uri.split(":", 2)[-1]
            if context_uri == source or (
                context_uri.startswith("spotify:playlist:")
                and context_id == source_id
            ):
                return None
        return context_uri

    def _harvest_active_context(
        self,
        playback: PlaybackState,
        queue_state: QueueState,
    ) -> list[TrackItem]:
        context_uri = self._active_context_uri(playback)
        if context_uri is None:
            return []
        excluded_ids = set(self._recently_queued_ids) | self._user_queued_ids
        observed_tracks: list[TrackItem] = []
        if playback.current_track is not None:
            observed_tracks.append(playback.current_track)
        observed_tracks.extend(queue_state.upcoming_tracks)
        context_tracks = [
            track for track in observed_tracks if track.track_id not in excluded_ids
        ]
        if self._library_db is not None and context_tracks:
            added = self._library_db.append_context_tracks(context_uri, context_tracks)
            if added:
                logger.info(
                    "Harvested %d new tracks from active context '%s'.",
                    added,
                    context_uri,
                )
        return context_tracks

    def _fallback_recommendations(
        self,
        targets: AudioTargets,
        limit: int,
        exclude_ids: set[str],
        target_vector: np.ndarray,
        weather_vector: dict[str, float],
        anchor_track_id: Optional[str],
    ) -> list[TrackItem]:
        if limit <= 0 or self.is_paused():
            return []
        source_playlist = self._config.spotify_source_playlist_id
        if source_playlist:
            return self._spotify_client.get_playlist_recommendations(
                source_playlist=source_playlist,
                targets=targets,
                limit=limit,
                exclude_track_ids=exclude_ids,
                anchor_track_id=anchor_track_id,
                current_weather_vector=weather_vector,
                target_vector_override=target_vector,
            )
        return self._spotify_client.get_recommendations(
            targets=targets,
            limit=limit,
            exclude_track_ids=exclude_ids,
            target_vector_override=target_vector,
        )

    def run_forever(self) -> None:
        logger.info(
            "WeatherDJEngine started (mode=%s, poll=%ds, min_queue=%d, enqueue_batch=%d, source_playlist=%s)",
            self._config.queue_mode,
            self._config.poll_interval_seconds,
            self._config.min_queue_threshold,
            self._config.tracks_to_enqueue,
            self._config.spotify_source_playlist_id or "spotify-recommendations",
        )

        while not self._stop_event.is_set():
            try:
                self.run_cycle()
            except (WeatherServiceError, SpotifyClientError) as exc:
                logger.error("Recoverable service error during cycle: %s", exc)
            except Exception:
                logger.exception("Unexpected error during daemon cycle.")

            self._stop_event.wait(timeout=self._config.poll_interval_seconds)

        logger.info("WeatherDJEngine exited cleanly.")

    def run_cycle(self) -> None:
        if self.is_paused():
            return

        now_mono = time.monotonic()
        playback = self._spotify_client.get_playback_state()
        if self.is_paused():
            return
        if playback is None or playback.device_id is None:
            self._process_playback_feedback(playback, None, now_mono)
            self._log_idle_once(
                "no_device",
                "Waiting for an active Spotify device. Start playing a track in Spotify.",
            )
            return

        if not playback.is_playing:
            self._process_playback_feedback(playback, None, now_mono)
            self._log_idle_once(
                f"paused:{playback.device_id}",
                "Playback is paused on '%s'. Waiting for playback to resume.",
                playback.device_name or playback.device_id,
            )
            return

        queue_state = self._spotify_client.get_queue()
        if self.is_paused():
            return
        self._process_playback_feedback(playback, queue_state, now_mono)
        previous_context_uri = self._prev_context_uri
        manual_additions = detect_manual_queue_additions(
            previous_context_uri,
            playback.context_uri,
            self._prev_upcoming_ids,
            queue_state.upcoming_tracks,
            set(self._recently_queued_ids),
        )
        if playback.context_uri is None:
            manual_additions = [
                track
                for track in manual_additions
                if track.track_id not in self._user_queued_ids
            ]
        self._prev_context_uri = playback.context_uri
        self._prev_upcoming_ids = [
            track.track_id for track in queue_state.upcoming_tracks
        ]
        currently_upcoming_ids = set(self._prev_upcoming_ids)
        self._user_queued_ids.update(track.track_id for track in manual_additions)
        active_user_ids = currently_upcoming_ids.copy()
        if (
            playback.current_track is not None
            and playback.current_track.track_id in self._user_queued_ids
        ):
            active_user_ids.add(playback.current_track.track_id)
        self._user_queued_ids.intersection_update(active_user_ids)
        self._user_queued_vectors = {
            track_id: vector
            for track_id, vector in self._user_queued_vectors.items()
            if track_id in active_user_ids
        }
        if self.is_paused():
            return
        visible_context_tracks = self._harvest_active_context(playback, queue_state)
        context_uri = self._active_context_uri(playback)
        context_pool: list[TrackItem] = []
        context_is_direct = False
        if context_uri is not None:
            if self.is_paused():
                return
            context_pool, context_is_direct = self._spotify_client.load_context_pool(
                context_uri
            )
            if not context_is_direct and visible_context_tracks:
                context_pool = list(
                    {
                        track.track_id: track
                        for track in [*context_pool, *visible_context_tracks]
                    }.values()
                )
            if playback.context_uri != previous_context_uri:
                logger.info(
                    "Following active %s '%s' (%d tracks).",
                    "direct playlist/album"
                    if context_is_direct
                    else "live-harvested personalized mix",
                    context_uri,
                    len(context_pool),
                )
        if self._config.queue_mode == "managed":
            upcoming_count = sum(
                1 for track in queue_state.upcoming_tracks
                if track.track_id in self._recently_queued_ids
                or track.track_id in self._user_queued_ids
            )
            queue_label = "weather-queued"
        else:
            upcoming_count = len(queue_state.upcoming_tracks)
            queue_label = "total upcoming"

        if upcoming_count >= self._config.min_queue_threshold and not manual_additions:
            self._log_idle_once(
                f"healthy:{upcoming_count}",
                "Queue has %d %s tracks (threshold=%d) on '%s'; waiting until below %d.",
                upcoming_count,
                queue_label,
                self._config.min_queue_threshold,
                playback.device_name or playback.device_id,
                self._config.min_queue_threshold,
            )
            return

        if self.is_paused():
            return
        weather = self._weather_client.get_current_weather()
        if self.is_paused():
            return
        gloom_streak_hours = 0.0
        if self._library_db is not None:
            self._library_db.record_weather_observation(weather, is_gloomy_weather(weather))
            if self._config.vitamin_d_enabled:
                gloom_streak_hours = self._library_db.get_gloom_streak_hours(
                    max_gap_hours=self._config.vitamin_d_max_gap_hours
                )

        targets = self._mapper.map_weather_to_audio(
            weather,
            now_utc=datetime.now(timezone.utc),
            gloom_streak_hours=gloom_streak_hours,
            vitamin_d_threshold_hours=self._config.vitamin_d_threshold_hours,
            vitamin_d_ramp_hours=self._config.vitamin_d_ramp_hours,
        )
        weather_vector = build_weather_vector(weather, targets)
        self._last_weather_vector = weather_vector
        with self._status_lock:
            self._latest_weather = {
                "location": weather.location_name,
                "condition": weather.condition_main,
                "description": weather.condition_description,
                "temperature_c": weather.temperature_c,
                "cloud_cover_pct": weather.cloud_cover_pct,
                "precipitation_mm_h": weather.precipitation_mm_h,
            }
            self._latest_profile = targets.mood_profile
        self._record_manual_queue_additions(manual_additions, weather_vector)
        if self.is_paused():
            return

        if upcoming_count >= self._config.min_queue_threshold:
            self._log_idle_once(
                f"healthy:{upcoming_count}",
                "Queue has %d %s tracks (threshold=%d) on '%s'; waiting until below %d.",
                upcoming_count,
                queue_label,
                self._config.min_queue_threshold,
                playback.device_name or playback.device_id,
                self._config.min_queue_threshold,
            )
            return

        self._last_idle_reason = None
        logger.info(
            "%s tracks (%d) below threshold (%d) on '%s'; replenishing.",
            queue_label.capitalize(),
            upcoming_count,
            self._config.min_queue_threshold,
            playback.device_name or playback.device_id,
        )

        logger.info(
            "Mapped weather (%s, %.1fC, clouds=%d%%, precip=%.2fmm/h) -> "
            "profile=%s [valence=%.2f, energy=%.2f, acoustic=%.2f, dance=%.2f, instrumental=%.2f, "
            "tempo=%.1f, sun=%.1fdeg, gloom_streak=%.1fh, vitamin_d=%.2f, seeds=%s]",
            weather.condition_main,
            weather.temperature_c,
            weather.cloud_cover_pct,
            weather.precipitation_mm_h,
            targets.mood_profile,
            targets.valence,
            targets.energy,
            targets.acousticness,
            targets.danceability,
            targets.instrumentalness,
            targets.tempo_bpm,
            targets.solar_elevation_deg,
            targets.gloom_streak_hours,
            targets.vitamin_d_factor,
            ",".join(targets.seed_genres),
        )
        if targets.vitamin_d_factor > 0.0:
            logger.info(
                "Vitamin D counter-weather mode active (gloom_streak=%.1fh, factor=%.2f): "
                "lifting targets toward warm, uplifting tracks.",
                targets.gloom_streak_hours,
                targets.vitamin_d_factor,
            )

        exclude_ids: set[str] = set(self._recently_queued_ids)
        if playback.current_track:
            exclude_ids.add(playback.current_track.track_id)
        exclude_ids.update(track.track_id for track in queue_state.upcoming_tracks)
        needed = max(
            self._config.tracks_to_enqueue,
            self._config.min_queue_threshold - upcoming_count,
        )

        anchor_track_id: Optional[str] = None
        for queued_track in reversed(queue_state.upcoming_tracks):
            if (
                queued_track.track_id in self._recently_queued_ids
                or queued_track.track_id in self._user_queued_ids
            ):
                anchor_track_id = queued_track.track_id
                break
        if (
            anchor_track_id is None
            and self._config.queue_mode != "managed"
            and queue_state.upcoming_tracks
        ):
            anchor_track_id = queue_state.upcoming_tracks[-1].track_id
        if anchor_track_id is None and playback.current_track:
            anchor_track_id = playback.current_track.track_id

        context_vibe: Optional[np.ndarray] = None
        if context_uri is not None:
            if self.is_paused():
                return
            context_vibe = self._spotify_client.compute_context_vibe_centroid(
                visible_context_tracks or context_pool
            )
        target_vector_override = self._build_adapted_target_vector(
            targets, playback, weather_vector, context_vibe
        )
        if self.is_paused():
            return

        if context_uri is not None:
            context_limit = int(
                round(
                    needed
                    * float(np.clip(self._config.context_playlist_ratio, 0.0, 1.0))
                )
            )
            recommendations = (
                self._spotify_client.get_recommendations_from_tracks(
                    tracks=context_pool,
                    targets=targets,
                    limit=context_limit,
                    exclude_track_ids=exclude_ids,
                    anchor_track_id=anchor_track_id,
                    current_weather_vector=weather_vector,
                    target_vector_override=target_vector_override,
                )
                if context_limit and context_pool
                else []
            )
            if self.is_paused():
                return
            fallback_exclude_ids = exclude_ids | {
                track.track_id for track in recommendations
            }
            recommendations.extend(
                self._fallback_recommendations(
                    targets,
                    needed - len(recommendations),
                    fallback_exclude_ids,
                    target_vector_override,
                    weather_vector,
                    anchor_track_id,
                )
            )
            if self.is_paused():
                return
            if len(recommendations) < needed and context_pool:
                if self.is_paused():
                    return
                context_exclude_ids = exclude_ids | {
                    track.track_id for track in recommendations
                }
                recommendations.extend(
                    self._spotify_client.get_recommendations_from_tracks(
                        tracks=context_pool,
                        targets=targets,
                        limit=needed - len(recommendations),
                        exclude_track_ids=context_exclude_ids,
                        anchor_track_id=anchor_track_id,
                        current_weather_vector=weather_vector,
                        target_vector_override=target_vector_override,
                    )
                )
        else:
            target_vector_override = self._build_adapted_target_vector(
                targets, playback, weather_vector
            )
            if self.is_paused():
                return
            recommendations = self._fallback_recommendations(
                targets=targets,
                limit=needed,
                exclude_ids=exclude_ids,
                target_vector=target_vector_override,
                weather_vector=weather_vector,
                anchor_track_id=anchor_track_id,
            )

        active_island = getattr(self._spotify_client, "last_active_island", None)
        if isinstance(active_island, tuple) and len(active_island) == 3:
            island_name, island_count, library_count = active_island
            logger.info(
                "Sonic island target: '%s' (%d/%d library tracks).",
                island_name,
                island_count,
                library_count,
            )

        if not recommendations:
            logger.warning("No eligible tracks returned for mood profile '%s'.", targets.mood_profile)
            return

        for track in recommendations:
            if self._stop_event.is_set() or self.is_paused():
                break
            self._spotify_client.enqueue_track(track, device_id=playback.device_id)
            self._recently_queued_ids.append(track.track_id)
            if self._library_db is not None:
                self._library_db.record_queued([track.track_id])
                self._library_db.save_queued_context(
                    track.track_id, targets.mood_profile, weather_vector
                )