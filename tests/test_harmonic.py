from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import MagicMock

from weather_dj.harmonic import (
    CamelotKey,
    camelot_distance,
    compatible_camelot_keys,
    to_camelot,
)
from weather_dj.library_db import LibraryCacheDB
from weather_dj.mapper import WeatherAudioMapper
from weather_dj.spotify_client import SpotifyPlaybackClient, TrackItem
from weather_dj.weather_client import WeatherData


class HarmonicUnitTests(unittest.TestCase):
    def test_pitch_class_and_mode_to_camelot(self) -> None:
        self.assertEqual(to_camelot(0, 1), CamelotKey(8, "B"))   # C major -> 8B
        self.assertEqual(to_camelot(9, 0), CamelotKey(8, "A"))   # A minor -> 8A
        self.assertEqual(to_camelot(11, 1), CamelotKey(1, "B"))  # B major -> 1B
        self.assertEqual(to_camelot(8, 0), CamelotKey(1, "A"))   # G# minor -> 1A
        self.assertEqual(to_camelot(0, 1).code, "8B")

        self.assertIsNone(to_camelot(None, 1))
        self.assertIsNone(to_camelot(0, None))
        self.assertIsNone(to_camelot(-1, 1))
        self.assertIsNone(to_camelot(12, 0))
        self.assertIsNone(to_camelot(5, 2))

    def test_wrap_around_adjacency_and_distance(self) -> None:
        anchor = CamelotKey(12, "A")
        compat = compatible_camelot_keys(anchor)
        self.assertEqual(
            compat,
            {
                CamelotKey(12, "A"),
                CamelotKey(11, "A"),
                CamelotKey(1, "A"),
                CamelotKey(12, "B"),
            },
        )
        self.assertEqual(camelot_distance(CamelotKey(12, "A"), CamelotKey(1, "A")), 1)
        self.assertEqual(camelot_distance(CamelotKey(12, "A"), CamelotKey(12, "B")), 1)
        self.assertEqual(camelot_distance(CamelotKey(8, "A"), CamelotKey(2, "A")), 6)

    def test_sequential_harmonic_chaining_and_weather_mode_bias(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db = LibraryCacheDB(str(Path(tmpdir) / "harmonic.sqlite3"))
            try:
                # Anchor track: C major (key=0, mode=1 -> 8B)
                # Compatible pool:
                # - t_8a: A minor (key=9, mode=0 -> 8A)
                # - t_9a: E minor (key=4, mode=0 -> 9A)
                # - t_10a: B minor (key=11, mode=0 -> 10A)
                # - t_9b: G major (key=7, mode=1 -> 9B)
                # - t_10b: D major (key=2, mode=1 -> 10B)
                # - t_far: F# major (key=6, mode=1 -> 2B) - incompatible with 8B/8A/9A/9B
                specs = [
                    ("anchor", 0, 1),
                    ("t_8a", 9, 0),
                    ("t_9a", 4, 0),
                    ("t_10a", 11, 0),
                    ("t_9b", 7, 1),
                    ("t_10b", 2, 1),
                    ("t_far", 6, 1),
                ]
                tracks = [
                    TrackItem(
                        uri=f"spotify:track:{tid}",
                        track_id=tid,
                        name=tid,
                        artists=("Artist",),
                        duration_ms=210_000,
                        popularity=60,
                    )
                    for tid, _, _ in specs
                ]
                db.upsert_source_tracks("liked", tracks)
                db.upsert_audio_features(
                    {
                        tid: {
                            "valence": 0.5,
                            "energy": 0.5,
                            "acousticness": 0.4,
                            "danceability": 0.5,
                            "tempo": 110.0,
                            "instrumentalness": 0.3,
                            "key": key,
                            "mode": mode,
                        }
                        for tid, key, mode in specs
                    }
                )

                client = SpotifyPlaybackClient(
                    "cid",
                    "csec",
                    "http://127.0.0.1:8888/callback",
                    library_db=db,
                    library_sync_ttl_seconds=21600,
                )
                client._sp = MagicMock()

                mapper = WeatherAudioMapper()
                rainy_weather = WeatherData(
                    location_name="London",
                    country="GB",
                    temperature_c=11.0,
                    feels_like_c=10.0,
                    precipitation_mm_h=4.0,
                    cloud_cover_pct=95,
                    condition_main="Rain",
                    condition_description="rain",
                    condition_id=501,
                    wind_speed_mps=5.0,
                    humidity_pct=90,
                    observed_at=datetime(2026, 6, 15, 12, 0, tzinfo=timezone.utc),
                    latitude=51.5,
                    longitude=-0.12,
                    timezone_offset_sec=3600,
                )
                rainy_targets = mapper.map_weather_to_audio(
                    rainy_weather, now_utc=datetime(2026, 6, 15, 12, 0, tzinfo=timezone.utc)
                )
                self.assertEqual(rainy_targets.preferred_mode, 0)

                rainy_chain = client.get_playlist_recommendations(
                    "liked",
                    rainy_targets,
                    limit=3,
                    exclude_track_ids={"anchor"},
                    anchor_track_id="anchor",
                )
                self.assertEqual(len(rainy_chain), 3)
                self.assertNotIn("t_far", [t.track_id for t in rainy_chain])

                # Verify valid harmonic chain starting from 8B
                key_map = {tid: to_camelot(k, m) for tid, k, m in specs}
                prev = key_map["anchor"]
                for t in rainy_chain:
                    curr = key_map[t.track_id]
                    self.assertIn(curr, compatible_camelot_keys(prev))
                    prev = curr
                # Rainy weather should pivot 8B -> 8A (minor) first
                self.assertEqual(key_map[rainy_chain[0].track_id].letter, "A")

                # Sunny weather should prefer B (major)
                sunny_weather = WeatherData(
                    location_name="Rome",
                    country="IT",
                    temperature_c=27.0,
                    feels_like_c=28.0,
                    precipitation_mm_h=0.0,
                    cloud_cover_pct=5,
                    condition_main="Clear",
                    condition_description="clear sky",
                    condition_id=800,
                    wind_speed_mps=2.0,
                    humidity_pct=40,
                    observed_at=datetime(2026, 6, 15, 12, 0, tzinfo=timezone.utc),
                    latitude=41.9,
                    longitude=12.5,
                    timezone_offset_sec=7200,
                )
                sunny_targets = mapper.map_weather_to_audio(
                    sunny_weather, now_utc=datetime(2026, 6, 15, 12, 0, tzinfo=timezone.utc)
                )
                self.assertEqual(sunny_targets.preferred_mode, 1)

                sunny_chain = client.get_playlist_recommendations(
                    "liked",
                    sunny_targets,
                    limit=2,
                    exclude_track_ids={"anchor"},
                    anchor_track_id="anchor",
                )
                self.assertEqual(len(sunny_chain), 2)
                self.assertEqual(key_map[sunny_chain[0].track_id].letter, "B")
            finally:
                db.close()

    def test_graceful_fallback_when_key_or_mode_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db = LibraryCacheDB(str(Path(tmpdir) / "missing_keys.sqlite3"))
            try:
                tracks = [
                    TrackItem(f"spotify:track:m{i}", f"m{i}", f"Track {i}", ("A",), 200_000)
                    for i in range(4)
                ]
                db.upsert_source_tracks("liked", tracks)
                db.upsert_audio_features(
                    {
                        "m0": {"valence": 0.5, "energy": 0.5, "acousticness": 0.5, "danceability": 0.5, "tempo": 110.0, "key": -1, "mode": None},
                        "m1": {"valence": 0.5, "energy": 0.5, "acousticness": 0.5, "danceability": 0.5, "tempo": 110.0, "key": None, "mode": 0},
                    }
                )
                client = SpotifyPlaybackClient(
                    "cid", "csec", "http://127.0.0.1:8888/callback", library_db=db
                )
                client._sp = MagicMock()
                targets = WeatherAudioMapper().map_weather_to_audio(
                    WeatherData(
                        "London", "GB", 15.0, 15.0, 0.0, 50, "Clouds", "clouds", 802, 3.0, 60,
                        datetime(2026, 6, 15, 12, 0, tzinfo=timezone.utc), 51.5, -0.12, 3600
                    ),
                    now_utc=datetime(2026, 6, 15, 12, 0, tzinfo=timezone.utc),
                )
                recs = client.get_playlist_recommendations(
                    "liked", targets, limit=3, anchor_track_id="m0"
                )
                self.assertEqual(len(recs), 3)
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
