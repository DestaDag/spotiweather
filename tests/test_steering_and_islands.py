from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np

from weather_dj.config import AppConfig
from weather_dj.engine import WeatherDJEngine
from weather_dj.library_db import LibraryCacheDB
from weather_dj.mapper import AudioTargets, WeatherAudioMapper
from weather_dj.spotify_client import PlaybackState, QueueState, SpotifyPlaybackClient, TrackItem
from weather_dj.vector_scorer import VectorScorer


def _config(db_path: str) -> AppConfig:
    return AppConfig(
        owm_api_key="test-key",
        owm_city="London",
        owm_lat=None,
        owm_lon=None,
        owm_units="metric",
        owm_max_daily_requests=1000,
        owm_cache_path=".weather-cache",
        spotify_client_id="client",
        spotify_client_secret="secret",
        spotify_redirect_uri="http://127.0.0.1:8888/callback",
        spotify_cache_path=".spotify-cache",
        spotify_source_playlist_id="liked",
        fallback_seed_genres=("indie",),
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


def _track(track_id: str, duration_ms: int = 180_000) -> TrackItem:
    return TrackItem(
        uri=f"spotify:track:{track_id}",
        track_id=track_id,
        name=f"Track {track_id}",
        artists=("Artist",),
        duration_ms=duration_ms,
        popularity=50,
    )


class SteeringAndIslandsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db = LibraryCacheDB(str(Path(self._tmpdir.name) / "library.sqlite3"))

    def tearDown(self) -> None:
        self.db.close()
        self._tmpdir.cleanup()

    def test_manual_override_activates_steering_and_positive_resonance_halo(self) -> None:
        manual_track = _track("manual", duration_ms=60_000)
        daemon_track = _track("daemon")
        weather = {
            "valence": 0.5,
            "energy": 0.5,
            "acousticness": 0.5,
            "danceability": 0.5,
            "instrumentalness": 0.5,
            "tempo_norm": 0.5,
            "cloud_norm": 0.8,
            "precip_norm": 0.2,
            "temp_norm": 0.4,
            "daylight_factor": 0.3,
        }
        client = SpotifyPlaybackClient("id", "secret", "http://localhost/callback")
        client._sp = MagicMock()
        manual_audio = np.array([0.85, 0.9, 0.1, 0.85, 0.05, 0.8])
        client.get_audio_vector_for_track = MagicMock(return_value=manual_audio)

        engine = WeatherDJEngine(
            _config(self.db._conn.execute("PRAGMA database_list").fetchone()[2]),
            MagicMock(),
            WeatherAudioMapper(),
            client,
            library_db=self.db,
        )
        engine._recently_queued_ids.extend(["daemon", "passive"])
        engine._last_weather_vector = weather

        engine._process_playback_feedback(
            PlaybackState(True, "device", "Speaker", daemon_track, 40_000),
            QueueState(None, (_track("passive"),)),
            100.0,
        )
        engine._process_playback_feedback(
            PlaybackState(True, "device", "Speaker", manual_track, 10_000),
            QueueState(None, (_track("passive"),)),
            101.0,
        )
        engine._process_playback_feedback(
            PlaybackState(True, "device", "Speaker", manual_track, 16_000),
            QueueState(None, (_track("passive"),)),
            107.0,
        )

        events = self.db.get_active_spatial_resonances(time.time(), 72.0)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["source"], "manual_override")
        self.assertEqual(events[0]["track_id"], "manual")

        base_target = np.full(6, 0.5)
        weather_array = np.array([weather[key] for key in (
            "valence", "energy", "acousticness", "danceability", "instrumentalness",
            "tempo_norm", "cloud_norm", "precip_norm", "temp_norm", "daylight_factor",
        )])
        effective, alpha = engine._live_steering.effective_target(
            base_target, weather_array, time.time(), 0.30, 1800, 0.35
        )
        self.assertGreater(alpha, 0.0)
        self.assertGreater(effective[1], base_target[1])

        near = manual_audio.copy()
        far = 1.0 - manual_audio
        candidates = np.stack([near, far])
        common = dict(
            candidate_matrix=candidates,
            target_vector=base_target,
            current_weather_vec=weather_array,
            skip_events=[],
            now_epoch=time.time(),
            audio_sigma=0.22,
            weather_sigma=0.35,
            half_life_hours=72.0,
            library_zscore_blend=0.0,
        )
        baseline = VectorScorer.score_candidates(**common)
        halo = VectorScorer.score_candidates(**common, resonance_events=events)
        self.assertGreater(halo[0] - baseline[0], halo[1] - baseline[1])

    def test_daemon_track_completion_resonance_is_recorded_once(self) -> None:
        client = SpotifyPlaybackClient("id", "secret", "http://localhost/callback")
        client._sp = MagicMock()
        client.get_audio_vector_for_track = MagicMock(
            return_value=np.array([0.6, 0.7, 0.3, 0.6, 0.2, 0.5])
        )
        engine = WeatherDJEngine(
            _config(str(Path(self._tmpdir.name) / "library.sqlite3")),
            MagicMock(),
            WeatherAudioMapper(),
            client,
            library_db=self.db,
        )
        track = _track("queued", duration_ms=100_000)
        engine._recently_queued_ids.append(track.track_id)
        engine._last_weather_vector = {"energy": 0.7}

        engine._process_playback_feedback(
            PlaybackState(True, "device", "Speaker", track, 85_000), None, 100.0
        )
        engine._process_playback_feedback(
            PlaybackState(True, "device", "Speaker", track, 90_000), None, 105.0
        )

        events = self.db.get_active_spatial_resonances(time.time(), 72.0)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["source"], "completion")

    def test_library_relative_zscore_prefers_relative_high_energy(self) -> None:
        energy = np.linspace(0.15, 0.45, 24)
        matrix = np.column_stack(
            [np.full(24, 0.5), energy, np.full(24, 0.4),
             np.full(24, 0.5), np.full(24, 0.2), np.full(24, 0.5)]
        )
        target = np.array([0.5, 0.80, 0.4, 0.5, 0.2, 0.5])
        weather = np.full(10, 0.5)
        scores = VectorScorer.score_candidates(
            candidate_matrix=matrix,
            target_vector=target,
            current_weather_vec=weather,
            skip_events=[],
            now_epoch=time.time(),
            audio_sigma=0.22,
            weather_sigma=0.35,
            half_life_hours=72.0,
            library_matrix=matrix,
            library_zscore_blend=0.60,
        )
        self.assertEqual(int(np.argmax(scores)), len(energy) - 1)
        self.assertTrue(np.all(np.isfinite(scores)))

    def test_kmeans_is_deterministic_and_handles_tiny_and_constant_inputs(self) -> None:
        matrix = np.vstack(
            [
                np.tile([0.0, 0.0, 0.0], (8, 1)) + np.arange(8)[:, None] * 0.001,
                np.tile([4.0, 4.0, 0.0], (8, 1)) + np.arange(8)[:, None] * 0.001,
            ]
        )
        model_a = VectorScorer.fit_sonic_islands(matrix, 2, seed=42)
        model_b = VectorScorer.fit_sonic_islands(matrix, 2, seed=42)
        self.assertIsNotNone(model_a)
        self.assertIsNotNone(model_b)
        assert model_a is not None and model_b is not None
        np.testing.assert_array_equal(model_a.labels, model_b.labels)
        np.testing.assert_allclose(model_a.centroids_z, model_b.centroids_z)
        self.assertTrue(np.all(np.isfinite(model_a.centroids_z)))
        self.assertEqual(len(set(model_a.island_names)), len(model_a.island_names))
        self.assertIsNone(VectorScorer.fit_sonic_islands(np.ones((7, 3)), 2))
        standardized, _, std = VectorScorer.standardize_library(np.ones((8, 3)))
        self.assertTrue(np.all(np.isfinite(standardized)))
        self.assertTrue(np.all(std >= 1e-3))


if __name__ == "__main__":
    unittest.main()
