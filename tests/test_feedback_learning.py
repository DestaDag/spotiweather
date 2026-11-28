from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

from weather_dj.config import AppConfig
from weather_dj.engine import WeatherDJEngine
from weather_dj.library_db import LibraryCacheDB
from weather_dj.mapper import WeatherAudioMapper, build_weather_vector
from weather_dj.spotify_client import PlaybackState, QueueState, SpotifyPlaybackClient, TrackItem
from weather_dj.weather_client import WeatherData


def _make_config(db_path: str) -> AppConfig:
    return AppConfig(
        owm_api_key="test-owm-key",
        owm_city="London,GB",
        owm_lat=None,
        owm_lon=None,
        owm_units="metric",
        owm_max_daily_requests=1000,
        owm_cache_path=".weather_cache.json",
        spotify_client_id="test-client-id",
        spotify_client_secret="test-client-secret",
        spotify_redirect_uri="http://127.0.0.1:8888/callback",
        spotify_cache_path=".spotify_token_cache",
        spotify_source_playlist_id="liked",
        fallback_seed_genres=("indie", "ambient"),
        poll_interval_seconds=15,
        min_queue_threshold=2,
        tracks_to_enqueue=2,
        weather_cache_ttl_seconds=300,
        recent_history_limit=50,
        queue_mode="managed",
        library_db_path=db_path,
        library_sync_ttl_seconds=21600,
        skip_threshold_seconds=20,
        feedback_weight=0.45,
        skip_cooldown_hours=24,
        log_level="INFO",
        log_format="text",
    )


def _track(tid: str, duration_ms: int = 210_000) -> TrackItem:
    return TrackItem(
        uri=f"spotify:track:{tid}",
        track_id=tid,
        name=f"Track {tid}",
        artists=("Artist",),
        duration_ms=duration_ms,
        popularity=60,
    )


class FeedbackLearningTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self._tmpdir.name) / "feedback.sqlite3")
        self.db = LibraryCacheDB(self.db_path)
        self.config = _make_config(self.db_path)
        self.mapper = WeatherAudioMapper()

    def tearDown(self) -> None:
        self.db.close()
        self._tmpdir.cleanup()

    def test_engine_records_skip_before_20s_and_keep_after_20s_without_duplicates(self) -> None:
        t_skip = _track("t_skip")
        t_keep = _track("t_keep")
        self.db.save_queued_context("t_skip", "rainy-reflective", {"precip_norm": 0.8})
        self.db.save_queued_context("t_keep", "rainy-reflective", {"precip_norm": 0.8})

        sp = MagicMock()
        sp.get_queue.return_value = QueueState(
            currently_playing=None, upcoming_tracks=(_track("u1"), _track("u2"))
        )
        weather_client = MagicMock()
        engine = WeatherDJEngine(self.config, weather_client, self.mapper, sp, library_db=self.db)
        # Pre-seed recent ids so queue_state has 2 managed tracks and doesn't trigger replenishment
        engine._recently_queued_ids.extend(["u1", "u2"])

        with patch("weather_dj.engine.time.monotonic", side_effect=[100.0, 108.0, 130.0, 145.0]):
            # Cycle 1: t_skip playing at 5s
            sp.get_playback_state.return_value = PlaybackState(True, "d1", "Speaker", t_skip, 5_000)
            engine.run_cycle()

            # Cycle 2 (8s later): changed to t_keep at 2s -> t_skip was skipped (<20s)
            sp.get_playback_state.return_value = PlaybackState(True, "d1", "Speaker", t_keep, 2_000)
            engine.run_cycle()

            # Cycle 3: t_keep reaches 25s -> KEEP recorded
            sp.get_playback_state.return_value = PlaybackState(True, "d1", "Speaker", t_keep, 25_000)
            engine.run_cycle()

            # Cycle 4: t_keep at 40s -> no duplicate KEEP
            sp.get_playback_state.return_value = PlaybackState(True, "d1", "Speaker", t_keep, 40_000)
            engine.run_cycle()

        fb = self.db.get_feedback_for_tracks(["t_skip", "t_keep"])
        self.assertEqual(len(fb["t_skip"]), 1)
        self.assertEqual(fb["t_skip"][0]["outcome"], "skip")
        self.assertLess(fb["t_skip"][0]["played_ms"], 20_000)

        self.assertEqual(len(fb["t_keep"]), 1)
        self.assertEqual(fb["t_keep"][0]["outcome"], "keep")
        self.assertEqual(fb["t_keep"][0]["played_ms"], 25_000)

    def test_engine_catches_fast_skip_of_upcoming_head_between_polls(self) -> None:
        t_head = _track("t_head", duration_ms=200_000)
        t_other = _track("t_other")
        self.db.save_queued_context("t_head", "midnight-rain-ambient", {"precip_norm": 0.9})

        sp = MagicMock()
        weather_client = MagicMock()
        engine = WeatherDJEngine(self.config, weather_client, self.mapper, sp, library_db=self.db)
        engine._recently_queued_ids.extend(["t_head", "t_other", "u2", "u3"])

        with patch("weather_dj.engine.time.monotonic", side_effect=[200.0, 210.0]):
            # Cycle 1: t_head is upcoming_tracks[0]
            sp.get_playback_state.return_value = PlaybackState(True, "d1", "Speaker", _track("cur"), 50_000)
            sp.get_queue.return_value = QueueState(None, (t_head, _track("u2")))
            engine.run_cycle()

            # Cycle 2 (10s later): t_head is gone from current AND upcoming -> fast-skip!
            sp.get_playback_state.return_value = PlaybackState(True, "d1", "Speaker", t_other, 3_000)
            sp.get_queue.return_value = QueueState(None, (_track("u2"), _track("u3")))
            engine.run_cycle()

        fb = self.db.get_feedback_for_tracks(["t_head"])
        self.assertEqual(len(fb["t_head"]), 1)
        self.assertEqual(fb["t_head"][0]["outcome"], "skip")

    def test_weather_conditioned_ranking_penalizes_rain_skip_only_in_rain(self) -> None:
        tracks = [_track("t_a"), _track("t_b")]
        self.db.upsert_source_tracks("liked", tracks)
        # Identical audio features for t_a and t_b
        self.db.upsert_audio_features(
            {
                "t_a": {"valence": 0.4, "energy": 0.4, "acousticness": 0.6, "danceability": 0.4, "tempo": 100.0, "instrumentalness": 0.4},
                "t_b": {"valence": 0.4, "energy": 0.4, "acousticness": 0.6, "danceability": 0.4, "tempo": 100.0, "instrumentalness": 0.4},
            }
        )

        rainy_weather = WeatherData(
            "London", "GB", 10.0, 9.0, 5.0, 95, "Rain", "rain", 501, 5.0, 90,
            datetime(2026, 6, 15, 12, 0, tzinfo=timezone.utc), 51.5, -0.12, 3600,
        )
        sunny_weather = WeatherData(
            "Rome", "IT", 28.0, 29.0, 0.0, 5, "Clear", "clear", 800, 2.0, 35,
            datetime(2026, 6, 15, 12, 0, tzinfo=timezone.utc), 41.9, 12.5, 7200,
        )

        rain_targets = self.mapper.map_weather_to_audio(
            rainy_weather, now_utc=datetime(2026, 6, 15, 12, 0, tzinfo=timezone.utc)
        )
        rain_vec = build_weather_vector(rainy_weather, rain_targets)

        sunny_targets = self.mapper.map_weather_to_audio(
            sunny_weather, now_utc=datetime(2026, 6, 15, 12, 0, tzinfo=timezone.utc)
        )
        sunny_vec = build_weather_vector(sunny_weather, sunny_targets)

        # t_a was skipped in rainy weather
        self.db.record_feedback("t_a", "skip", 4_000, rain_targets.mood_profile, rain_vec)

        client = SpotifyPlaybackClient(
            "cid",
            "csec",
            "http://127.0.0.1:8888/callback",
            library_db=self.db,
            feedback_weight=0.45,
            skip_cooldown_hours=24,
        )
        client._sp = MagicMock()

        # Under rainy weather, t_b should be strongly preferred over t_a
        rain_recs = client.get_playlist_recommendations(
            "liked", rain_targets, limit=1, current_weather_vector=rain_vec
        )
        self.assertEqual(rain_recs[0].track_id, "t_b")

        # Under sunny weather, t_a has zero cooldown/skip penalty (distance == t_b)
        from weather_dj.spotify_client import compute_feedback_adjustment
        import time

        fb_rows = self.db.get_feedback_for_tracks(["t_a"])["t_a"]
        rain_adj = compute_feedback_adjustment(fb_rows, rain_vec, time.time(), 0.45, 24)
        sunny_adj = compute_feedback_adjustment(fb_rows, sunny_vec, time.time(), 0.45, 24)
        self.assertGreater(rain_adj, 0.8)
        self.assertLess(sunny_adj, 0.05)


if __name__ == "__main__":
    unittest.main()
