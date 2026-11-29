from __future__ import annotations

import logging
import threading
import time
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from weather_dj.config import AppConfig
    from weather_dj.library_db import LibraryCacheDB
    from weather_dj.spotify_client import SpotifyPlaybackClient, TrackItem
    from weather_dj.vector_scorer import VectorScorer

logger = logging.getLogger(__name__)


class PlaybackSkipMonitor:
    """
    Background daemon thread that polls Spotify playback to detect skipped tracks.
    A skip is defined as a track change before 35% (configurable) completion.
    """

    def __init__(
        self,
        spotify_client: SpotifyPlaybackClient,
        library_db: LibraryCacheDB,
        config: AppConfig,
        vector_scorer_cls: type[VectorScorer],
    ) -> None:
        self._sp = spotify_client
        self._db = library_db
        self._config = config
        self._scorer = vector_scorer_cls()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        # State for skip detection
        self._last_track_id: Optional[str] = None
        self._last_duration_ms: int = 0
        self._max_progress_ms: int = 0
        self._last_weather_vec: Optional[list[float]] = None
        self._was_playing: bool = False

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="SkipMonitor", daemon=True)
        self._thread.start()
        logger.info("Playback skip monitor started.")

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5.0)
            self._thread = None
        logger.info("Playback skip monitor stopped.")

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                self._poll()
            except Exception as exc:
                logger.error("Error in skip monitor poll loop: %s", exc, exc_info=True)

            self._stop_event.wait(self._config.skip_poll_interval_seconds)

    def _poll(self) -> None:
        state = self._sp.get_playback_state()
        if not state:
            return

        track = state.current_track
        current_id = track.track_id if track else None

        # Track change detected
        if current_id != self._last_track_id:
            if self._last_track_id and self._last_duration_ms >= 15000:
                # We transitioned away from a track of significant length
                # Check if it was skipped
                completion_ratio = self._max_progress_ms / self._last_duration_ms
                if completion_ratio < self._config.skip_completion_threshold:
                    self._record_skip(self._last_track_id, completion_ratio)

            # Reset for new track
            if track:
                self._last_track_id = track.track_id
                self._last_duration_ms = track.duration_ms
                self._max_progress_ms = state.progress_ms
                # Snapshot current weather vector
                from weather_dj.engine import WeatherDJEngine
                # We need a way to get current weather data.
                # In a real app, we'd probably have it shared or passed in.
                # Since we don't have direct access here, we'll try to find it via engine or client.
                # For now, let's assume the monitor can fetch it.
            else:
                self._last_track_id = None
                self._last_duration_ms = 0
                self._max_progress_ms = 0
                self._last_weather_vec = None
        else:
            # Still same track, update progress
            if state.is_playing:
                self._max_progress_ms = max(self._max_progress_ms, state.progress_ms)

        self._was_playing = state.is_playing

    def _record_skip(self, track_id: str, completion_ratio: float) -> None:
        # Resolve audio vector
        params = self._db.get_audio_params_for_track(track_id)
        # We need the track object too for metadata fallback
        # Let's see if we can get it from DB.
        # (Assuming we have it cached in tracks table)
        # For simplicity, we'll use a dummy track if not found, 
        # but the DB should have it if it's from our playlist.
        
        # We also need the weather vector from when it was playing.
        # If we didn't snapshot it, we use current.
        
        # This implementation requires integration with the weather client.
        # I'll add a way to get current weather vector to the monitor.
        pass
