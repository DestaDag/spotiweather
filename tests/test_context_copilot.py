from __future__ import annotations

import tempfile
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from spotipy.exceptions import SpotifyException

from weather_dj.config import AppConfig
from weather_dj.engine import WeatherDJEngine
from weather_dj.library_db import LibraryCacheDB
from weather_dj.mapper import AudioTargets, WeatherAudioMapper
from weather_dj.spotify_client import (
    PlaybackState,
    QueueState,
    SpotifyPlaybackClient,
    TrackItem,
)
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
        "context_follow_enabled": True,
        "context_harvest_enabled": False,
        "context_playlist_ratio": 0.70,
        "context_vibe_steering_weight": 0.35,
        "current_track_steering_weight": 0.20,
    }
    values.update(overrides)
    return AppConfig(**values)  # type: ignore[arg-type]


def _track(track_id: str, popularity: int = 50) -> TrackItem:
    return TrackItem(
        uri=f"spotify:track:{track_id}",
        track_id=track_id,
        name=f"Track {track_id}",
        artists=("Artist",),
        duration_ms=180_000,
        popularity=popularity,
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


def _targets() -> AudioTargets:
    return AudioTargets(
        valence=0.2,
        energy=0.2,
        acousticness=0.2,
        danceability=0.2,
        instrumentalness=0.2,
        tempo_bpm=60.0,
        seed_genres=("indie",),
        mood_profile="test",
    )


class ContextCopilotTests(unittest.TestCase):
    def test_context_harvesting_is_disabled_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text(
                "\n".join(
                    (
                        "OWM_API_KEY=test-key",
                        "OWM_CITY=London",
                        "SPOTIFY_CLIENT_ID=client",
                        "SPOTIFY_CLIENT_SECRET=secret",
                        "SPOTIFY_REDIRECT_URI=http://localhost/callback",
                    )
                ),
                encoding="utf-8",
            )
            with patch.dict("os.environ", {}, clear=True):
                config = AppConfig.from_env(env_file)

        self.assertFalse(config.context_harvest_enabled)

    def test_direct_context_playlist_mixes_context_and_fallback_quotas(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = _config(
                str(Path(tmp) / "library.sqlite3"),
                tracks_to_enqueue=4,
                context_playlist_ratio=0.5,
            )
            spotify = MagicMock()
            spotify.get_playback_state.return_value = PlaybackState(
                True,
                "device",
                "Speaker",
                _track("current"),
                1_000,
                "spotify:playlist:active",
                "playlist",
            )
            spotify.get_queue.return_value = QueueState(None, ())
            spotify.get_track_audio_vector.return_value = np.zeros(6)
            spotify.load_context_pool.return_value = (
                [_track("context-1"), _track("context-2"), _track("context-3")],
                True,
            )
            spotify.compute_context_vibe_centroid.return_value = None
            spotify.get_recommendations_from_tracks.return_value = [
                _track("context-pick-1"),
                _track("context-pick-2"),
            ]
            spotify.get_playlist_recommendations.return_value = [
                _track("liked-pick-1"),
                _track("liked-pick-2"),
            ]
            weather_client = MagicMock()
            weather_client.get_current_weather.return_value = _weather()
            engine = WeatherDJEngine(
                config, weather_client, WeatherAudioMapper(), spotify
            )

            with self.assertLogs("weather_dj.engine", level="INFO") as first_cycle:
                engine.run_cycle()

            context_call = spotify.get_recommendations_from_tracks.call_args
            self.assertEqual(
                sum(
                    "Following active" in record.getMessage()
                    for record in first_cycle.records
                ),
                1,
            )
            self.assertEqual(context_call.kwargs["limit"], 2)
            fallback_call = spotify.get_playlist_recommendations.call_args
            self.assertEqual(fallback_call.kwargs["limit"], 2)
            self.assertEqual(
                [call.args[0].track_id for call in spotify.enqueue_track.call_args_list],
                [
                    "context-pick-1",
                    "context-pick-2",
                    "liked-pick-1",
                    "liked-pick-2",
                ],
            )
            self.assertEqual(
                fallback_call.kwargs["target_vector_override"].shape, (6,)
            )
            with self.assertLogs("weather_dj.engine", level="INFO") as next_cycle:
                engine.run_cycle()
            self.assertFalse(
                any(
                    "Following active" in record.getMessage()
                    for record in next_cycle.records
                )
            )

    def test_album_context_reads_paginated_simplified_tracks_and_caches_them(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = LibraryCacheDB(str(Path(tmp) / "library.sqlite3"))
            client = SpotifyPlaybackClient(
                "id",
                "secret",
                "http://localhost/callback",
                library_db=db,
            )
            client._sp = MagicMock()
            client._sp.album_tracks.side_effect = [
                {
                    "items": [
                        {
                            "id": "album-track-1",
                            "uri": "spotify:track:album-track-1",
                            "name": "First",
                            "artists": [{"id": "artist-1", "name": "Artist"}],
                            "duration_ms": 190_000,
                        }
                    ],
                    "next": "next-page",
                },
                {
                    "items": [
                        {
                            "id": "album-track-2",
                            "uri": "spotify:track:album-track-2",
                            "name": "Second",
                            "artists": [{"name": "Artist"}],
                            "duration_ms": 200_000,
                        }
                    ],
                    "next": None,
                },
            ]
            try:
                tracks, direct = client.load_context_pool("spotify:album:album-id")

                self.assertTrue(direct)
                self.assertEqual([track.track_id for track in tracks], [
                    "album-track-1",
                    "album-track-2",
                ])
                self.assertEqual(tracks[0].popularity, 50)
                self.assertEqual(
                    len(db.get_tracks_for_source("spotify:album:album-id")), 2
                )
                self.assertEqual(client._sp.album_tracks.call_count, 2)
                self.assertEqual(
                    db.append_context_tracks(
                        "spotify:album:album-id", [_track("album-track-3")]
                    ),
                    1,
                )
                self.assertEqual(
                    [
                        track.track_id
                        for track, _ in db.get_tracks_for_source(
                            "spotify:album:album-id"
                        )
                    ],
                    ["album-track-1", "album-track-2", "album-track-3"],
                )
            finally:
                db.close()

    def test_playback_context_uri_and_type_are_exposed(self) -> None:
        client = SpotifyPlaybackClient(
            "id", "secret", "http://localhost/callback"
        )
        client._sp = MagicMock()
        client._sp.current_playback.return_value = {
            "is_playing": True,
            "device": {"id": "device", "name": "Speaker"},
            "item": {
                "id": "track",
                "uri": "spotify:track:track",
                "type": "track",
                "name": "Track",
                "artists": [{"name": "Artist"}],
                "duration_ms": 180_000,
            },
            "context": {
                "uri": "spotify:playlist:active",
                "type": "playlist",
            },
        }

        playback = client.get_playback_state()

        self.assertIsNotNone(playback)
        assert playback is not None
        self.assertEqual(playback.context_uri, "spotify:playlist:active")
        self.assertEqual(playback.context_type, "playlist")

    def test_collection_and_personalized_contexts_use_source_playlist_without_harvesting(
        self,
    ) -> None:
        contexts = (
            ("spotify:playlist:37i9dQZFmix", "playlist", False),
            ("spotify:user:someone:collection", "playlist", False),
            ("spotify:playlist:liked-special", "collection", True),
        )
        for context_uri, context_type, harvest_enabled in contexts:
            with self.subTest(context_uri=context_uri, context_type=context_type):
                with tempfile.TemporaryDirectory() as tmp:
                    db = LibraryCacheDB(str(Path(tmp) / "library.sqlite3"))
                    config = _config(
                        str(Path(tmp) / "library.sqlite3"),
                        context_harvest_enabled=harvest_enabled,
                    )
                    client = SpotifyPlaybackClient(
                        "id",
                        "secret",
                        "http://localhost/callback",
                        library_db=db,
                    )
                    client._sp = MagicMock()
                    current = _track("current")
                    client.get_playback_state = MagicMock(
                        return_value=PlaybackState(
                            True,
                            "device",
                            "Speaker",
                            current,
                            1_000,
                            context_uri,
                            context_type,
                        )
                    )
                    client.get_queue = MagicMock(
                        return_value=QueueState(None, ())
                    )
                    client.get_track_audio_vector = MagicMock(
                        return_value=np.zeros(6)
                    )
                    fallback_tracks = [
                        _track("liked-pick-1"),
                        _track("liked-pick-2"),
                    ]
                    client.get_playlist_recommendations = MagicMock(
                        return_value=fallback_tracks
                    )
                    client.enqueue_track = MagicMock()
                    weather_client = MagicMock()
                    weather_client.get_current_weather.return_value = _weather()
                    engine = WeatherDJEngine(
                        config, weather_client, WeatherAudioMapper(), client,
                        library_db=db,
                    )

                    try:
                        with (
                            patch.object(
                                db,
                                "append_context_tracks",
                                wraps=db.append_context_tracks,
                            ) as append_context_tracks,
                            patch.object(
                                client,
                                "load_context_pool",
                                wraps=client.load_context_pool,
                            ) as load_context_pool,
                        ):
                            engine.run_cycle()

                        append_context_tracks.assert_not_called()
                        load_context_pool.assert_not_called()
                        client._sp.playlist_items.assert_not_called()
                        client.get_playlist_recommendations.assert_called_once()
                        self.assertEqual(
                            client.get_playlist_recommendations.call_args.kwargs[
                                "source_playlist"
                            ],
                            "liked",
                        )
                        self.assertEqual(
                            [
                                call.args[0].track_id
                                for call in client.enqueue_track.call_args_list
                            ],
                            ["liked-pick-1", "liked-pick-2"],
                        )
                    finally:
                        db.close()

    def test_user_playlist_and_album_contexts_remain_followable(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = _config(str(Path(tmp) / "library.sqlite3"))
            spotify = MagicMock()
            weather_client = MagicMock()
            engine = WeatherDJEngine(
                config, weather_client, WeatherAudioMapper(), spotify
            )

            for context_uri in (
                "spotify:playlist:user-created",
                "spotify:album:user-album",
            ):
                with self.subTest(context_uri=context_uri):
                    playback = PlaybackState(
                        True,
                        "device",
                        "Speaker",
                        _track("current"),
                        1_000,
                        context_uri,
                        "playlist" if ":playlist:" in context_uri else "album",
                    )
                    self.assertEqual(
                        engine._active_context_uri(playback),
                        context_uri,
                    )

    def test_empty_and_404_playlist_reads_are_cached_during_cooldown(self) -> None:
        for failure in ("empty", "404"):
            with self.subTest(failure=failure):
                client = SpotifyPlaybackClient(
                    "id",
                    "secret",
                    "http://localhost/callback",
                    max_retries=0,
                )
                client._sp = MagicMock()
                if failure == "empty":
                    client._sp.playlist_items.return_value = {
                        "items": [],
                        "next": None,
                    }
                else:
                    client._sp.playlist_items.side_effect = SpotifyException(
                        http_status=404, code=-1, msg="not found"
                    )

                first_tracks, first_direct = client.load_context_pool(
                    "spotify:playlist:37i9dQZFempty"
                )
                second_tracks, second_direct = client.load_context_pool(
                    "spotify:playlist:37i9dQZFempty"
                )

                self.assertEqual(first_tracks, [])
                self.assertEqual(second_tracks, [])
                self.assertFalse(first_direct)
                self.assertFalse(second_direct)
                self.assertEqual(client._sp.playlist_items.call_count, 1)

    def test_restricted_mix_harvests_incrementally_and_cools_down(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            context_uri = "spotify:playlist:37i9dQZFmix"
            db = LibraryCacheDB(str(Path(tmp) / "library.sqlite3"))
            config = _config(
                str(Path(tmp) / "library.sqlite3"),
                min_queue_threshold=3,
                tracks_to_enqueue=2,
                current_track_steering_weight=0.0,
                context_vibe_steering_weight=0.8,
                context_harvest_enabled=True,
            )
            client = SpotifyPlaybackClient(
                "id",
                "secret",
                "http://localhost/callback",
                library_db=db,
                max_retries=0,
            )
            client._sp = MagicMock()
            client._sp.playlist_items.side_effect = SpotifyException(
                http_status=403, code=-1, msg="restricted"
            )
            bright_features = {
                "has_spotify_features": True,
                "valence": 0.95,
                "energy": 0.90,
                "acousticness": 0.10,
                "danceability": 0.90,
                "instrumentalness": 0.10,
                "tempo": 152.0,
                "key": None,
                "mode": None,
            }
            current = _track("visible-current")
            visible = _track("visible-upcoming")
            daemon = _track("daemon-queued")
            manual = _track("manual-queued")
            for track in (current, visible, daemon, manual):
                client._audio_features_cache[track.track_id] = dict(bright_features)
            fallback_pick = _track("liked-pick")
            client.get_playlist_recommendations = MagicMock(
                return_value=[fallback_pick]
            )
            client.enqueue_track = MagicMock()

            playback = PlaybackState(
                True,
                "device",
                "Speaker",
                current,
                5_000,
                context_uri,
                "playlist",
            )
            queue = QueueState(None, (visible, daemon, manual))
            client.get_playback_state = MagicMock(return_value=playback)
            client.get_queue = MagicMock(return_value=queue)
            weather_client = MagicMock()
            weather_client.get_current_weather.return_value = _weather()
            mapper = MagicMock()
            mapper.map_weather_to_audio.return_value = _targets()
            engine = WeatherDJEngine(
                config, weather_client, mapper, client, library_db=db
            )
            engine._recently_queued_ids.append(daemon.track_id)
            engine._user_queued_ids.add(manual.track_id)

            try:
                engine.run_cycle()

                harvested = db.get_tracks_for_source(context_uri)
                self.assertEqual(
                    {track.track_id for track, _ in harvested},
                    {current.track_id, visible.track_id},
                )
                liked_call = client.get_playlist_recommendations.call_args.kwargs
                context_centroid = client.compute_context_vibe_centroid(
                    [current, visible]
                )
                expected = (
                    0.2 * np.array([0.2, 0.2, 0.2, 0.2, 0.2, 0.0])
                    + 0.8 * context_centroid
                )
                np.testing.assert_allclose(
                    liked_call["target_vector_override"], expected
                )
                self.assertGreater(
                    liked_call["target_vector_override"][0],
                    _targets().valence,
                )

                engine.run_cycle()
                self.assertEqual(client._sp.playlist_items.call_count, 1)
                self.assertGreater(
                    client._restricted_context_until[context_uri], time.time()
                )
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
