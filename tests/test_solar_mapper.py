from __future__ import annotations

import unittest
from datetime import datetime, timezone

from weather_dj.mapper import WeatherAudioMapper, compute_solar_elevation_deg
from weather_dj.weather_client import WeatherData


def _rainy_weather(lat: float, lon: float, tz_offset_sec: int, name: str) -> WeatherData:
    return WeatherData(
        location_name=name,
        country="IT" if lon > 0 else "US",
        temperature_c=13.0,
        feels_like_c=12.0,
        precipitation_mm_h=3.2,
        cloud_cover_pct=90,
        condition_main="Rain",
        condition_description="moderate rain",
        condition_id=501,
        wind_speed_mps=4.0,
        humidity_pct=88,
        observed_at=datetime(2026, 6, 15, 12, 0, tzinfo=timezone.utc),
        latitude=lat,
        longitude=lon,
        timezone_offset_sec=tz_offset_sec,
    )


class SolarMapperTests(unittest.TestCase):
    def setUp(self) -> None:
        self.mapper = WeatherAudioMapper()

    def _assert_bounds(self, targets) -> None:
        for attr in ("valence", "energy", "acousticness", "danceability", "instrumentalness"):
            val = getattr(targets, attr)
            self.assertGreaterEqual(val, 0.0, f"{attr} below 0.0")
            self.assertLessEqual(val, 1.0, f"{attr} above 1.0")
        self.assertGreaterEqual(targets.tempo_bpm, 60.0)
        self.assertLessEqual(targets.tempo_bpm, 175.0)
        self.assertLessEqual(len(targets.seed_genres), 5)

    def test_trento_rain_2pm_vs_midnight(self) -> None:
        # Trento: 46.07 N, 11.12 E, CEST = UTC+2 (7200s) in June
        weather = _rainy_weather(46.07, 11.12, 7200, "Trento")
        # 14:00 local CEST == 12:00 UTC
        day_utc = datetime(2026, 6, 15, 12, 0, tzinfo=timezone.utc)
        # 00:00 midnight local CEST == 22:00 UTC
        night_utc = datetime(2026, 6, 15, 22, 0, tzinfo=timezone.utc)

        day_targets = self.mapper.map_weather_to_audio(weather, now_utc=day_utc)
        night_targets = self.mapper.map_weather_to_audio(weather, now_utc=night_utc)

        self._assert_bounds(day_targets)
        self._assert_bounds(night_targets)

        self.assertGreater(day_targets.solar_elevation_deg, 30.0)
        self.assertLess(night_targets.solar_elevation_deg, -10.0)

        self.assertGreater(night_targets.instrumentalness, day_targets.instrumentalness + 0.35)
        self.assertGreaterEqual(night_targets.instrumentalness, 0.65)
        self.assertLess(night_targets.tempo_bpm, day_targets.tempo_bpm - 15.0)
        self.assertLess(night_targets.energy, day_targets.energy - 0.20)
        self.assertEqual(day_targets.mood_profile, "rainy-daytime-groove")
        self.assertEqual(night_targets.mood_profile, "midnight-rain-ambient")

    def test_seattle_rain_2pm_vs_midnight(self) -> None:
        # Seattle: 47.61 N, -122.33 W, PDT = UTC-7 (-25200s) in June
        weather = _rainy_weather(47.61, -122.33, -25200, "Seattle")
        # 14:00 local PDT == 21:00 UTC
        day_utc = datetime(2026, 6, 15, 21, 0, tzinfo=timezone.utc)
        # 00:00 midnight local PDT == 07:00 UTC
        night_utc = datetime(2026, 6, 15, 7, 0, tzinfo=timezone.utc)

        day_targets = self.mapper.map_weather_to_audio(weather, now_utc=day_utc)
        night_targets = self.mapper.map_weather_to_audio(weather, now_utc=night_utc)

        self._assert_bounds(day_targets)
        self._assert_bounds(night_targets)

        self.assertGreater(night_targets.instrumentalness, day_targets.instrumentalness + 0.35)
        self.assertLess(night_targets.tempo_bpm, day_targets.tempo_bpm - 15.0)
        self.assertLess(night_targets.energy, day_targets.energy - 0.20)

    def test_solar_elevation_helper_equator_noon(self) -> None:
        # Equinox around noon at equator/prime meridian should be near ~90 deg
        elev = compute_solar_elevation_deg(0.0, 0.0, datetime(2026, 3, 20, 12, 7, tzinfo=timezone.utc))
        self.assertGreater(elev, 85.0)


if __name__ == "__main__":
    unittest.main()
