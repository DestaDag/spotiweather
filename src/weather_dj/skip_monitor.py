from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Optional

import numpy as np

if TYPE_CHECKING:
    from weather_dj.config import AppConfig
    from weather_dj.library_db import LibraryCacheDB
    from weather_dj.spotify_client import PlaybackState, SpotifyPlaybackClient, TrackItem
    from weather_dj.vector_scorer import VectorScorer

logger = logging.getLogger(__name__)

_WEATHER_KEYS = (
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


@dataclass(frozen=True, slots=True)
class _SteeringSnapshot:
    audio_vector: np.ndarray
    weather_vector: np.ndarray
    activated_at: float


class LiveSteeringState:
    """Thread-safe, short-lived target adjustment activated by manual playback."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._snapshot: Optional[_SteeringSnapshot] = None

    def activate(
        self,
        audio_vector: list[float] | np.ndarray,
        weather_vector: list[float] | np.ndarray,
        activated_at: Optional[float] = None,
    ) -> None:
        snapshot = _SteeringSnapshot(
            np.asarray(audio_vector, dtype=np.float64).copy(),
            np.asarray(weather_vector, dtype=np.float64).copy(),
            time.time() if activated_at is None else float(activated_at),
        )
        with self._lock:
            self._snapshot = snapshot

    def effective_target(
        self,
        base_target: np.ndarray,
        current_weather_vector: np.ndarray,
        now_epoch: float,
        strength: float,
        ttl_seconds: int,
        weather_sigma: float,
    ) -> tuple[np.ndarray, float]:
        target = np.asarray(base_target, dtype=np.float64)
        with self._lock:
            snapshot = self._snapshot
            if snapshot is None:
                return target.copy(), 0.0
            audio_vector = snapshot.audio_vector.copy()
            weather_vector = snapshot.weather_vector.copy()
            activated_at = snapshot.activated_at

        if audio_vector.shape != target.shape or weather_vector.shape != current_weather_vector.shape:
            return target.copy(), 0.0
        age = max(0.0, now_epoch - activated_at)
        if age >= ttl_seconds or ttl_seconds <= 0:
            return target.copy(), 0.0
        weather_dist_sq = float(np.sum((current_weather_vector - weather_vector) ** 2))
        weather_similarity = float(
            np.exp(-weather_dist_sq / (2 * max(weather_sigma, 1e-9) ** 2))
        )
        alpha = strength * max(0.0, 1.0 - age / ttl_seconds) * weather_similarity
        return (1.0 - alpha) * target + alpha * audio_vector, alpha


class PlaybackSkipMonitor:
    """
    Background daemon thread that polls Spotify playback to detect skipped tracks.
    A skip is defined as a track change before 35% (configurable) completion.
    """

    def __init__(
        self,
        spotify_client: SpotifyPlaybackClient,
        library_db: Optional[LibraryCacheDB],
        config: AppConfig,
        vector_scorer_cls: type[VectorScorer],
        live_steering_state: Optional[LiveSteeringState] = None,
        is_paused: Optional[Callable[[], bool]] = None,
    ) -> None:
        self._sp = spotify_client
        self._db = library_db
        self._config = config
        self._scorer = vector_scorer_cls()
        self._live_steering_state = live_steering_state
        self._is_paused_callback = is_paused or (lambda: False)
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        # State for skip detection
        self._last_track_id: Optional[str] = None
        self._last_duration_ms: int = 0
        self._max_progress_ms: int = 0
        self._last_weather_vec: Optional[list[float]] = None
        self._was_playing: bool = False
        self._resonance_track_id: Optional[str] = None
        self._resonance_track: Optional[TrackItem] = None
        self._resonance_max_progress_ms: int = 0
        self._resonance_logged: bool = False
        self._manual_candidate_id: Optional[str] = None
        self._manual_candidate_progress_ms: int = 0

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

    def is_paused(self) -> bool:
        return self._is_paused_callback()

    def _poll(self) -> None:
        if self.is_paused():
            return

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

    def observe_playback(
        self,
        playback: Optional[PlaybackState],
        daemon_queued_ids: set[str],
        previous_upcoming_id: Optional[str],
        weather_vector: Optional[dict[str, float]],
    ) -> None:
        if self._db is None:
            return
        track = playback.current_track if playback is not None else None
        track_id = track.track_id if track is not None else None

        if track_id != self._resonance_track_id:
            if (
                self._resonance_track is not None
                and not self._resonance_logged
                and self._resonance_track_id in daemon_queued_ids
                and self._resonance_track.duration_ms > 0
                and self._resonance_max_progress_ms / self._resonance_track.duration_ms
                >= self._config.resonance_completion_threshold
            ):
                self._record_resonance(
                    self._resonance_track,
                    "completion",
                    self._config.resonance_initial_weight,
                    weather_vector,
                )

            previous_track_id = self._resonance_track_id
            self._resonance_track_id = track_id
            self._resonance_track = track
            self._resonance_max_progress_ms = playback.progress_ms if playback else 0
            self._resonance_logged = False
            self._manual_candidate_id = None
            if (
                playback is not None
                and playback.is_playing
                and track is not None
                and previous_track_id is not None
                and track_id not in daemon_queued_ids
                and track_id != previous_upcoming_id
            ):
                self._manual_candidate_id = track_id
                self._manual_candidate_progress_ms = playback.progress_ms
        elif playback is not None:
            self._resonance_max_progress_ms = max(
                self._resonance_max_progress_ms, playback.progress_ms
            )

        if (
            playback is not None
            and track is not None
            and playback.is_playing
            and track_id in daemon_queued_ids
            and not self._resonance_logged
            and track.duration_ms > 0
            and (
                self._resonance_max_progress_ms / track.duration_ms
                >= self._config.resonance_completion_threshold
            )
        ):
            self._record_resonance(
                track,
                "completion",
                self._config.resonance_initial_weight,
                weather_vector,
            )
            self._resonance_logged = True

        if (
            playback is not None
            and playback.is_playing
            and track is not None
            and track_id == self._manual_candidate_id
        ):
            played_ms = max(0, playback.progress_ms - self._manual_candidate_progress_ms)
            confirmed = played_ms >= 15_000 or (
                track.duration_ms > 0 and playback.progress_ms / track.duration_ms >= 0.20
            )
            if confirmed:
                self._record_resonance(
                    track,
                    "manual_override",
                    self._config.manual_override_weight,
                    weather_vector,
                )
                self._manual_candidate_id = None

    def _record_resonance(
        self,
        track: TrackItem,
        source: str,
        initial_weight: float,
        current_weather_vector: Optional[dict[str, float]],
    ) -> None:
        from weather_dj.vector_scorer import VectorScorer

        db = self._db
        if db is None:
            return
        if source == "manual_override":
            weather = current_weather_vector
        else:
            context = db.get_queued_context(track.track_id)
            weather = context[1] if context is not None else current_weather_vector
        if weather is None:
            weather = {key: 0.5 for key in _WEATHER_KEYS}

        raw_audio = self._sp.get_audio_vector_for_track(track)
        if isinstance(raw_audio, (np.ndarray, list, tuple)):
            audio = np.asarray(raw_audio, dtype=np.float64)
            if audio.shape != (6,):
                audio = VectorScorer.build_audio_vector(
                    track, db.get_audio_params_for_track(track.track_id)
                )
        else:
            audio = VectorScorer.build_audio_vector(
                track, db.get_audio_params_for_track(track.track_id)
            )
        weather_array = np.array([weather.get(key, 0.5) for key in _WEATHER_KEYS])
        db.record_spatial_resonance(
            track.track_id,
            source,
            audio.tolist(),
            weather_array.tolist(),
            initial_weight,
        )
        if source == "manual_override" and self._live_steering_state is not None:
            self._live_steering_state.activate(audio, weather_array)
            logger.info(
                "Manual override detected: '%s' — activating live steering (strength=%.2f) "
                "& positive resonance halo",
                track.display_name,
                self._config.live_steering_strength,
            )
        elif source == "completion":
            logger.info(
                "Recorded completion resonance: track=%s, initial_weight=%.2f",
                track.display_name,
                initial_weight,
            )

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
