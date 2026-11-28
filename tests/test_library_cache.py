from __future__ import annotations

from datetime import datetime, timezone
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import requests
from spotipy.exceptions import SpotifyException

from weather_dj.config import AppConfig
from weather_dj.engine import WeatherDJEngine
from weather_dj.library_db import LibraryCacheDB
from weather_dj.mapper import AudioTargets, WeatherAudioMapper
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


def _sample_tracks() -> list[TrackItem]:
    return [
        TrackItem(
            uri="spotify:track:t1",
            track_id="t1",
            name="Track One",
            artists=("Artist A",),
            duration_ms=200_000,
            artist_ids=("a1",),
            popularity=70,
        ),
        TrackItem(
            uri="spotify:track:t2",
            track_id="t2",
            name="Track Two",
            artists=("Artist B",),
            duration_ms=260_000,
            artist_ids=("a2",),
            popularity=40,
        ),
        TrackItem(
            uri="spotify:track:t3",
            track_id="t3",
            name="Track Three",
            artists=("Artist C",),
            duration_ms=180_000,
            artist_ids=("a3",),
            popularity=85,
        ),
    ]


class LibraryCacheIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self._tmpdir.name) / "test_library.sqlite3")
        self.db = LibraryCacheDB(self.db_path)
        self.targets = AudioTargets(
            valence=0.6,
            energy=0.7,
            acousticness=0.2,
            danceability=0.7,
            tempo_bpm=120.0,
            seed_genres=("indie", "pop"),
            mood_profile="upbeat",
        )

    def tearDown(self) -> None:
        self.db.close()
        self._tmpdir.cleanup()

    def test_fresh_cache_hit_performs_zero_spotify_api_calls(self) -> None:
        tracks = _sample_tracks()
        self.db.upsert_source_tracks("liked", tracks)
        self.db.upsert_audio_features(
            {
                "t1": {"valence": 0.6, "energy": 0.7, "acousticness": 0.2, "danceability": 0.7, "tempo": 120.0},
                "t2": {"valence": 0.2, "energy": 0.3, "acousticness": 0.8, "danceability": 0.3, "tempo": 80.0},
                "t3": {"valence": 0.8, "energy": 0.8, "acousticness": 0.1, "danceability": 0.8, "tempo": 128.0},
            }
        )

        client = SpotifyPlaybackClient(
            client_id="cid",
            client_secret="csec",
            redirect_uri="http://127.0.0.1:8888/callback",
            library_db=self.db,
            library_sync_ttl_seconds=21600,
        )
        client._sp = MagicMock()

        recs = client.get_playlist_recommendations("liked", self.targets, limit=2)

        self.assertEqual(len(recs), 2)
        self.assertTrue({r.track_id for r in recs}.issubset({"t1", "t2", "t3"}))
        client._sp.current_user_saved_tracks.assert_not_called()
        client._sp.playlist_items.assert_not_called()
        client._sp.audio_features.assert_not_called()
        client._sp.artists.assert_not_called()

    def test_stale_cache_falls_back_on_network_error_and_429(self) -> None:
        tracks = _sample_tracks()
        self.db.upsert_source_tracks("liked", tracks)
        # Force sync_state to appear stale
        with self.db._conn:
            self.db._conn.execute(
                "UPDATE sync_state SET last_synced_at = 0 WHERE source_key = 'liked'"
            )

        client = SpotifyPlaybackClient(
            client_id="cid",
            client_secret="csec",
            redirect_uri="http://127.0.0.1:8888/callback",
            max_retries=0,
            library_db=self.db,
            library_sync_ttl_seconds=60,
        )
        client._sp = MagicMock()

        # 1. Network error fallback
        client._sp.current_user_saved_tracks.side_effect = requests.ConnectionError("offline")
        recs_net = client.get_playlist_recommendations("liked", self.targets, limit=2)
        self.assertEqual(len(recs_net), 2)

        # 2. HTTP 429 fallback
        client._sp.current_user_saved_tracks.side_effect = SpotifyException(
            http_status=429, code=-1, msg="Rate limited", headers={"Retry-After": "1"}
        )
        recs_429 = client.get_playlist_recommendations("liked", self.targets, limit=2)
        self.assertEqual(len(recs_429), 2)

    def test_queue_history_persists_across_engine_instances(self) -> None:
        tracks = _sample_tracks()
        self.db.upsert_source_tracks("liked", tracks)
        config = _make_config(self.db_path)

        weather_client = MagicMock()
        weather_client.get_current_weather.return_value = WeatherData(
            location_name="London",
            country="GB",
            temperature_c=20.0,
            feels_like_c=19.5,
            precipitation_mm_h=0.0,
            cloud_cover_pct=10,
            condition_main="Clear",
            condition_description="clear sky",
            condition_id=800,
            wind_speed_mps=3.0,
            humidity_pct=50,
            observed_at=datetime.now(timezone.utc),
        )
        mapper = WeatherAudioMapper()

        sp1 = SpotifyPlaybackClient(
            client_id="cid",
            client_secret="csec",
            redirect_uri="http://127.0.0.1:8888/callback",
            library_db=self.db,
            library_sync_ttl_seconds=21600,
        )
        sp1._sp = MagicMock()
        sp1.get_playback_state = MagicMock(
            return_value=PlaybackState(
                is_playing=True,
                device_id="dev1",
                device_name="Speaker",
                current_track=None,
                progress_ms=0,
            )
        )
        sp1.get_queue = MagicMock(return_value=QueueState(currently_playing=None, upcoming_tracks=()))
        sp1.enqueue_track = MagicMock()

        engine1 = WeatherDJEngine(config, weather_client, mapper, sp1, library_db=self.db)
        engine1.run_cycle()

        queued_first = [call.args[0].track_id for call in sp1.enqueue_track.call_args_list]
        self.assertEqual(len(queued_first), 2)

        # New engine instance should pre-seed _recently_queued_ids from SQLite and exclude them
        sp2 = SpotifyPlaybackClient(
            client_id="cid",
            client_secret="csec",
            redirect_uri="http://127.0.0.1:8888/callback",
            library_db=self.db,
            library_sync_ttl_seconds=21600,
        )
        sp2._sp = MagicMock()
        sp2.get_playback_state = sp1.get_playback_state
        sp2.get_queue = sp1.get_queue
        sp2.enqueue_track = MagicMock()

        engine2 = WeatherDJEngine(config, weather_client, mapper, sp2, library_db=self.db)
        self.assertEqual(set(engine2._recently_queued_ids), set(queued_first))

        engine2.run_cycle()
        queued_second = [call.args[0].track_id for call in sp2.enqueue_track.call_args_list]
        self.assertEqual(len(queued_second), 1)
        self.assertNotIn(queued_second[0], queued_first)


if __name__ == "__main__":
    unittest.main()
