from __future__ import annotations

import sqlite3
import tempfile
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

from weather_dj.config import AppConfig
from weather_dj.engine import WeatherDJEngine, detect_manual_queue_additions
from weather_dj.library_db import LibraryCacheDB
from weather_dj.mapper import AudioTargets, WeatherAudioMapper
from weather_dj.spotify_client import PlaybackState, QueueState, TrackItem
from weather_dj.weather_client import WeatherData


def _config(db_path: str, **overrides: object) -> AppConfig:
    values: dict[str, object] = {
        "owm_api_key": "test-key",
        "owm_city": "London",
        "owm_lat": None,
        "owm_lon": None,
        "owm_units": "metric",
        "owm_max_daily_requests": 1000,
        "owm_cache_path": ".weather-cache",
        "spotify_client_id": "client",
        "spotify_client_secret": "secret",
        "spotify_redirect_uri": "http://127.0.0.1:8888/callback",
        "spotify_cache_path": ".spotify-cache",
        "spotify_source_playlist_id": "liked",
        "fallback_seed_genres": ("indie",),
        "poll_interval_seconds": 15,
        "min_queue_threshold": 2,
        "tracks_to_enqueue": 2,
        "weather_cache_ttl_seconds": 300,
        "recent_history_limit": 50,
        "queue_mode": "managed",
        "library_db_path": db_path,
        "library_sync_ttl_seconds": 21600,
        "skip_threshold_seconds": 20,
        "feedback_weight": 0.45,
        "skip_cooldown_hours": 24,
        "log_level": "INFO",
        "log_format": "text",
        "current_track_steering_weight": 0.20,
        "manual_queue_steering_weight": 0.45,
        "manual_queue_resonance_weight": 0.70,
    }
    values.update(overrides)
    return AppConfig(**values)  # type: ignore[arg-type]


def _track(track_id: str) -> TrackItem:
    return TrackItem(
        uri=f"spotify:track:{track_id}",
        track_id=track_id,
        name=f"Song {track_id}",
        artists=("Artist",),
        duration_ms=180_000,
    )


def _weather() -> WeatherData:
    return WeatherData(
        location_name="London",
        country="GB",
        temperature_c=18.0,
        feels_like_c=18.0,
        precipitation_mm_h=0.0,
        cloud_cover_pct=20,
        condition_main="Clear",
        condition_description="clear sky",
        condition_id=800,
        wind_speed_mps=2.0,
        humidity_pct=50,
        observed_at=datetime.now(timezone.utc),
    )


class ManualAdaptationTests(unittest.TestCase):
    def test_detects_inserted_track_ahead_of_twenty_item_playlist(self) -> None:
        previous = [_track(f"p{i}") for i in range(20)]
        inserted = _track("manual")

        additions = detect_manual_queue_additions(
            "spotify:playlist:one",
            "spotify:playlist:one",
            [track.track_id for track in previous],
            [inserted, *previous[:19]],
            set(),
        )

        self.assertEqual([track.track_id for track in additions], ["manual"])

    def test_ignores_playlist_tail_shift_and_playlist_switch(self) -> None:
        previous = [_track(f"p{i}") for i in range(20)]
        shifted_tail = _track("playlist-tail")
        tail_additions = detect_manual_queue_additions(
            "spotify:playlist:one",
            "spotify:playlist:one",
            [track.track_id for track in previous],
            [*previous[1:], shifted_tail],
            set(),
        )
        switched_additions = detect_manual_queue_additions(
            "spotify:playlist:one",
            "spotify:playlist:two",
            [track.track_id for track in previous],
            [_track("new-playlist-track"), *previous[:19]],
            set(),
        )

        self.assertEqual(tail_additions, [])
        self.assertEqual(switched_additions, [])

    def test_missing_context_treats_non_daemon_queue_tracks_as_manual(self) -> None:
        additions = detect_manual_queue_additions(
            "spotify:playlist:one",
            None,
            ["already-upcoming"],
            [_track("already-upcoming"), _track("new"), _track("daemon")],
            {"daemon"},
        )

        self.assertEqual(
            [track.track_id for track in additions], ["already-upcoming", "new"]
        )

    def test_managed_queue_counts_user_tracks_and_anchors_replenishment(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = _config(str(Path(tmp) / "library.sqlite3"))
            spotify = MagicMock()
            spotify.get_playback_state.return_value = PlaybackState(
                True, "device", "Speaker", _track("current"), 10_000
            )
            spotify.get_queue.side_effect = [
                QueueState(None, (_track("manual-1"), _track("manual-2"))),
                QueueState(None, (_track("manual-2"),)),
            ]
            spotify.get_track_audio_vector.side_effect = lambda track: np.full(
                6, 0.25 if track.track_id == "manual-1" else 0.75
            )
            spotify.get_playlist_recommendations.return_value = [_track("recommendation")]
            weather_client = MagicMock()
            weather_client.get_current_weather.return_value = _weather()
            db = LibraryCacheDB(config.library_db_path)
            try:
                engine = WeatherDJEngine(
                    config, weather_client, WeatherAudioMapper(), spotify, library_db=db
                )
                engine.run_cycle()
                spotify.get_playlist_recommendations.assert_not_called()
                self.assertEqual(engine._user_queued_ids, {"manual-1", "manual-2"})
                resonances = db.get_active_spatial_resonances(time.time(), 72.0)
                self.assertEqual(
                    {event["source"] for event in resonances}, {"manual_queue"}
                )
                self.assertTrue(
                    all(
                        event["initial_weight"] == config.manual_queue_resonance_weight
                        for event in resonances
                    )
                )

                engine.run_cycle()
                kwargs = spotify.get_playlist_recommendations.call_args.kwargs
                self.assertEqual(kwargs["anchor_track_id"], "manual-2")
                self.assertEqual(kwargs["limit"], 2)
            finally:
                db.close()

    def test_target_blends_current_track_then_manual_steering_with_bounds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = _config(str(Path(tmp) / "library.sqlite3"))
            spotify = MagicMock()
            current_audio = np.array([1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
            spotify.get_track_audio_vector.return_value = current_audio
            engine = WeatherDJEngine(
                config, MagicMock(), WeatherAudioMapper(), spotify
            )
            targets = AudioTargets(
                valence=0.2,
                energy=0.2,
                acousticness=0.2,
                danceability=0.2,
                instrumentalness=0.2,
                tempo_bpm=60.0,
                seed_genres=("indie",),
                mood_profile="test",
            )
            weather = {key: 0.5 for key in (
                "valence", "energy", "acousticness", "danceability",
                "instrumentalness", "tempo_norm", "cloud_norm", "precip_norm",
                "temp_norm", "daylight_factor",
            )}
            weather_array = np.full(10, 0.5)
            manual_audio = np.zeros(6)
            engine._live_steering.activate(manual_audio, weather_array, time.time())

            actual = engine._build_adapted_target_vector(
                targets,
                PlaybackState(True, "device", "Speaker", _track("current"), 0),
                weather,
            )
            base = np.array([0.2, 0.2, 0.2, 0.2, 0.2, 0.0])
            current_blend = 0.8 * base + 0.2 * current_audio
            expected = 0.55 * current_blend + 0.45 * manual_audio

            np.testing.assert_allclose(actual, expected, atol=1e-6)
            self.assertTrue(np.all((actual >= 0.0) & (actual <= 1.0)))

    def test_existing_resonance_table_migrates_to_accept_manual_queue(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "legacy.sqlite3")
            with sqlite3.connect(path) as connection:
                connection.execute(
                    """
                    CREATE TABLE spatial_resonance_events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        track_id TEXT NOT NULL,
                        recorded_at REAL NOT NULL,
                        source TEXT NOT NULL CHECK(source IN ('completion', 'manual_override')),
                        audio_vector_json TEXT NOT NULL,
                        weather_vector_json TEXT NOT NULL,
                        initial_weight REAL NOT NULL
                    )
                    """
                )
                connection.execute(
                    """
                    INSERT INTO spatial_resonance_events (
                        track_id, recorded_at, source, audio_vector_json,
                        weather_vector_json, initial_weight
                    ) VALUES ('old-track', ?, 'completion', '[]', '[]', 0.3)
                    """,
                    (time.time(),),
                )

            db = LibraryCacheDB(path)
            try:
                db.record_spatial_resonance(
                    "manual-track", "manual_queue", [0.5] * 6, [0.5] * 10, 0.7
                )
                sources = {
                    event["source"]
                    for event in db.get_active_spatial_resonances(time.time(), 72.0)
                }
                self.assertEqual(sources, {"completion", "manual_queue"})
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
