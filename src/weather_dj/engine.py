from __future__ import annotations

import logging
import threading
import time
from collections import deque
from datetime import datetime, timezone
from typing import Optional

import numpy as np

from weather_dj.config import AppConfig
from weather_dj.library_db import LibraryCacheDB, is_gloomy_weather
from weather_dj.mapper import WeatherAudioMapper, build_weather_vector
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
        self._live_steering = LiveSteeringState()
        self._resonance_monitor = PlaybackSkipMonitor(
            spotify_client, library_db, config, VectorScorer, self._live_steering
        )
        if hasattr(self._spotify_client, "set_live_steering_state"):
            self._spotify_client.set_live_steering_state(self._live_steering)
        self._stop_event = threading.Event()
        self._recently_queued_ids: deque[str] = deque(maxlen=config.recent_history_limit)
        if self._library_db is not None:
            recent = self._library_db.get_recently_queued_ids(config.recent_history_limit)
            self._recently_queued_ids.extend(reversed(recent))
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
        now_mono = time.monotonic()
        playback = self._spotify_client.get_playback_state()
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
        self._process_playback_feedback(playback, queue_state, now_mono)
        if self._config.queue_mode == "managed":
            upcoming_count = sum(
                1 for track in queue_state.upcoming_tracks
                if track.track_id in self._recently_queued_ids
            )
            queue_label = "weather-queued"
        else:
            upcoming_count = len(queue_state.upcoming_tracks)
            queue_label = "total upcoming"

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

        weather = self._weather_client.get_current_weather()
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

        if self._config.spotify_source_playlist_id:
            anchor_track_id: Optional[str] = None
            if self._config.queue_mode == "managed":
                for queued_track in reversed(queue_state.upcoming_tracks):
                    if queued_track.track_id in self._recently_queued_ids:
                        anchor_track_id = queued_track.track_id
                        break
            elif queue_state.upcoming_tracks:
                anchor_track_id = queue_state.upcoming_tracks[-1].track_id

            if anchor_track_id is None and playback.current_track:
                anchor_track_id = playback.current_track.track_id

            recommendations = self._spotify_client.get_playlist_recommendations(
                source_playlist=self._config.spotify_source_playlist_id,
                targets=targets,
                limit=needed,
                exclude_track_ids=exclude_ids,
                anchor_track_id=anchor_track_id,
                current_weather_vector=weather_vector,
            )
        else:
            recommendations = self._spotify_client.get_recommendations(
                targets=targets,
                limit=needed,
                exclude_track_ids=exclude_ids,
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
            if self._stop_event.is_set():
                break
            self._spotify_client.enqueue_track(track, device_id=playback.device_id)
            self._recently_queued_ids.append(track.track_id)
            if self._library_db is not None:
                self._library_db.record_queued([track.track_id])
                self._library_db.save_queued_context(
                    track.track_id, targets.mood_profile, weather_vector
                )