from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone

from weather_dj.library_db import LibraryCacheDB, is_gloomy_weather
from weather_dj.mapper import WeatherAudioMapper
from weather_dj.weather_client import WeatherData


def _make_weather(
    observed_at: datetime,
    *,
    condition_main: str = "Rain",
    condition_id: int = 501,
    cloud_cover_pct: int = 90,
    precipitation_mm_h: float = 2.5,
    temperature_c: float = 12.0,
) -> WeatherData:
    return WeatherData(
        location_name="Seattle",
        country="US",
        temperature_c=temperature_c,
        feels_like_c=temperature_c - 1.0,
        precipitation_mm_h=precipitation_mm_h,
        cloud_cover_pct=cloud_cover_pct,
        condition_main=condition_main,
        condition_description=condition_main.lower(),
        condition_id=condition_id,
        wind_speed_mps=3.5,
        humidity_pct=85,
        observed_at=observed_at,
        latitude=47.6062,
        longitude=-122.3321,
        timezone_offset_sec=-25200,
    )


class VitaminDTests(unittest.TestCase):
    def setUp(self) -> None:
        self.db = LibraryCacheDB(":memory:")
        self.mapper = WeatherAudioMapper()

    def tearDown(self) -> None:
        self.db.close()

    def test_record_weather_observation_deduplicates_observed_at(self) -> None:
        ts = datetime(2026, 11, 20, 12, 0, tzinfo=timezone.utc)
        rainy = _make_weather(ts)
        self.db.record_weather_observation(rainy, is_gloomy_weather(rainy))
        self.db.record_weather_observation(rainy, is_gloomy_weather(rainy))
        self.db.record_weather_observation(rainy, is_gloomy_weather(rainy))

        count = self.db._conn.execute("SELECT COUNT(*) FROM weather_history").fetchone()[0]
        self.assertEqual(count, 1)

    def test_gloom_streak_accumulates_resets_on_clear_and_resets_on_gap(self) -> None:
        base = datetime(2026, 11, 20, 0, 0, tzinfo=timezone.utc)

        # Sunny observation at t=0
        sunny = _make_weather(
            base,
            condition_main="Clear",
            condition_id=800,
            cloud_cover_pct=10,
            precipitation_mm_h=0.0,
            temperature_c=20.0,
        )
        self.db.record_weather_observation(sunny, is_gloomy_weather(sunny))

        # Consecutive gloomy observations from t=10h to t=70h (60h streak), every 12h (< 36h gap)
        for offset_h in (10, 22, 34, 46, 58, 70):
            w = _make_weather(base + timedelta(hours=offset_h))
            self.db.record_weather_observation(w, is_gloomy_weather(w))

        now_epoch = (base + timedelta(hours=70, minutes=5)).timestamp()
        streak = self.db.get_gloom_streak_hours(now_epoch=now_epoch, max_gap_hours=36.0)
        self.assertAlmostEqual(streak, 60.0, places=4)

        # Gap from latest observation exceeding max_gap_hours resets streak to 0.0
        stale_now_epoch = (base + timedelta(hours=70 + 37)).timestamp()
        self.assertEqual(
            self.db.get_gloom_streak_hours(now_epoch=stale_now_epoch, max_gap_hours=36.0),
            0.0,
        )

        # Sunny observation at t=71h immediately resets streak to 0.0
        sunny_after = _make_weather(
            base + timedelta(hours=71),
            condition_main="Clear",
            condition_id=800,
            cloud_cover_pct=5,
            precipitation_mm_h=0.0,
            temperature_c=21.0,
        )
        self.db.record_weather_observation(sunny_after, is_gloomy_weather(sunny_after))
        self.assertEqual(
            self.db.get_gloom_streak_hours(
                now_epoch=(base + timedelta(hours=71, minutes=5)).timestamp(),
                max_gap_hours=36.0,
            ),
            0.0,
        )

        # Internal gap > max_gap_hours truncates older gloomy segment
        base2 = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
        db2 = LibraryCacheDB(":memory:")
        try:
            for offset_h in (0, 10, 50, 60):  # 40h gap between 10h and 50h
                w = _make_weather(base2 + timedelta(hours=offset_h))
                db2.record_weather_observation(w, is_gloomy_weather(w))
            streak2 = db2.get_gloom_streak_hours(
                now_epoch=(base2 + timedelta(hours=61)).timestamp(),
                max_gap_hours=36.0,
            )
            self.assertAlmostEqual(streak2, 10.0, places=4)
        finally:
            db2.close()

    def test_mapper_vitamin_d_uplift_at_72h_vs_2h_streak(self) -> None:
        # Seattle 2pm local PDT/PST-ish (21:00 UTC)
        day_utc = datetime(2026, 6, 15, 21, 0, tzinfo=timezone.utc)
        rainy = _make_weather(day_utc)

        short_targets = self.mapper.map_weather_to_audio(
            rainy,
            now_utc=day_utc,
            gloom_streak_hours=2.0,
            vitamin_d_threshold_hours=48.0,
            vitamin_d_ramp_hours=24.0,
        )
        vitamin_d_targets = self.mapper.map_weather_to_audio(
            rainy,
            now_utc=day_utc,
            gloom_streak_hours=72.0,
            vitamin_d_threshold_hours=48.0,
            vitamin_d_ramp_hours=24.0,
        )

        self.assertEqual(short_targets.vitamin_d_factor, 0.0)
        self.assertEqual(vitamin_d_targets.vitamin_d_factor, 1.0)
        self.assertEqual(vitamin_d_targets.gloom_streak_hours, 72.0)

        self.assertGreater(vitamin_d_targets.valence, short_targets.valence + 0.25)
        self.assertGreater(vitamin_d_targets.energy, short_targets.energy + 0.10)
        self.assertGreater(vitamin_d_targets.danceability, short_targets.danceability + 0.10)
        self.assertGreater(vitamin_d_targets.tempo_bpm, short_targets.tempo_bpm)
        self.assertEqual(short_targets.preferred_mode, 0)
        self.assertEqual(vitamin_d_targets.preferred_mode, 1)
        self.assertTrue(vitamin_d_targets.mood_profile.endswith("+vitamin-d"))
        self.assertIn("soul", vitamin_d_targets.seed_genres)
        self.assertLessEqual(len(vitamin_d_targets.seed_genres), 5)

        for attr in ("valence", "energy", "acousticness", "danceability", "instrumentalness"):
            val = getattr(vitamin_d_targets, attr)
            self.assertGreaterEqual(val, 0.0, f"{attr} below 0.0")
            self.assertLessEqual(val, 1.0, f"{attr} above 1.0")
        self.assertGreaterEqual(vitamin_d_targets.tempo_bpm, 60.0)
        self.assertLessEqual(vitamin_d_targets.tempo_bpm, 175.0)


if __name__ == "__main__":
    unittest.main()
