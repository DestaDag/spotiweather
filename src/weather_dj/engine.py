from __future__ import annotations

import logging
import threading
from collections import deque
from typing import Optional

from weather_dj.config import AppConfig
from weather_dj.library_db import LibraryCacheDB
from weather_dj.mapper import WeatherAudioMapper
from weather_dj.spotify_client import SpotifyClientError, SpotifyPlaybackClient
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
        self._stop_event = threading.Event()
        self._recently_queued_ids: deque[str] = deque(maxlen=config.recent_history_limit)
        if self._library_db is not None:
            recent = self._library_db.get_recently_queued_ids(config.recent_history_limit)
            self._recently_queued_ids.extend(reversed(recent))
        self._last_idle_reason: Optional[str] = None

    def stop(self) -> None:
        logger.info("Shutdown signal received; stopping WeatherDJEngine.")
        self._stop_event.set()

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
        playback = self._spotify_client.get_playback_state()
        if playback is None or playback.device_id is None:
            self._log_idle_once(
                "no_device",
                "Waiting for an active Spotify device. Start playing a track in Spotify.",
            )
            return

        if not playback.is_playing:
            self._log_idle_once(
                f"paused:{playback.device_id}",
                "Playback is paused on '%s'. Waiting for playback to resume.",
                playback.device_name or playback.device_id,
            )
            return

        queue_state = self._spotify_client.get_queue()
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
        targets = self._mapper.map_weather_to_audio(weather)

        logger.info(
            "Mapped weather (%s, %.1fC, clouds=%d%%, precip=%.2fmm/h) -> "
            "profile=%s [valence=%.2f, energy=%.2f, acoustic=%.2f, dance=%.2f, tempo=%.1f, seeds=%s]",
            weather.condition_main,
            weather.temperature_c,
            weather.cloud_cover_pct,
            weather.precipitation_mm_h,
            targets.mood_profile,
            targets.valence,
            targets.energy,
            targets.acousticness,
            targets.danceability,
            targets.tempo_bpm,
            ",".join(targets.seed_genres),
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
            recommendations = self._spotify_client.get_playlist_recommendations(
                source_playlist=self._config.spotify_source_playlist_id,
                targets=targets,
                limit=needed,
                exclude_track_ids=exclude_ids,
            )
        else:
            recommendations = self._spotify_client.get_recommendations(
                targets=targets,
                limit=needed,
                exclude_track_ids=exclude_ids,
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