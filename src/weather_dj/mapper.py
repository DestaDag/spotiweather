from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Iterable, Optional

from weather_dj.weather_client import WeatherData


@dataclass(frozen=True, slots=True)
class AudioTargets:
    valence: float              # 0.0 (sad/dark) -> 1.0 (happy/euphoric)
    energy: float               # 0.0 (calm)     -> 1.0 (intense)
    acousticness: float         # 0.0 (electric) -> 1.0 (acoustic)
    danceability: float         # 0.0 (ambient)  -> 1.0 (groovy)
    tempo_bpm: float            # Beats per minute
    seed_genres: tuple[str, ...]
    mood_profile: str
    instrumentalness: float = 0.25   # 0.0 (vocal) -> 1.0 (instrumental)
    solar_elevation_deg: float = 15.0
    preferred_mode: Optional[int] = None   # 0=minor, 1=major, None=neutral
    mode_bias_strength: float = 0.0
    vitamin_d_factor: float = 0.0
    gloom_streak_hours: float = 0.0


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


def build_weather_vector(weather: WeatherData, targets: AudioTargets) -> dict[str, float]:
    """Build a compact normalized [0.0, 1.0] weather-audio feature vector for feedback learning."""
    day_t = _clamp((targets.solar_elevation_deg + 12.0) / 47.0)
    daylight_factor = day_t * day_t * (3.0 - 2.0 * day_t)
    return {
        "valence": round(_clamp(targets.valence), 4),
        "energy": round(_clamp(targets.energy), 4),
        "acousticness": round(_clamp(targets.acousticness), 4),
        "danceability": round(_clamp(targets.danceability), 4),
        "instrumentalness": round(_clamp(targets.instrumentalness), 4),
        "tempo_norm": round(_clamp((targets.tempo_bpm - 60.0) / 115.0), 4),
        "cloud_norm": round(_clamp(weather.cloud_cover_pct / 100.0), 4),
        "precip_norm": round(_clamp(weather.precipitation_mm_h / 8.0), 4),
        "temp_norm": round(_clamp(weather.temperature_c / 30.0), 4),
        "daylight_factor": round(daylight_factor, 4),
    }


def compute_solar_elevation_deg(lat: float, lon: float, dt_utc: datetime) -> float:
    """
    Compute solar elevation angle in degrees using astronomical declination
    and hour-angle trigonometry (stdlib math only).
    """
    if dt_utc.tzinfo is None:
        utc = dt_utc.replace(tzinfo=timezone.utc)
    else:
        utc = dt_utc.astimezone(timezone.utc)

    day_of_year = utc.timetuple().tm_yday
    utc_hours = utc.hour + (utc.minute / 60.0) + (utc.second / 3600.0)

    gamma = (2.0 * math.pi / 365.0) * (day_of_year - 1 + (utc_hours - 12.0) / 24.0)
    decl_rad = (
        0.006918
        - 0.399912 * math.cos(gamma)
        + 0.070257 * math.sin(gamma)
        - 0.006758 * math.cos(2.0 * gamma)
        + 0.000907 * math.sin(2.0 * gamma)
        - 0.002697 * math.cos(3.0 * gamma)
        + 0.00148 * math.sin(3.0 * gamma)
    )
    eq_time_min = 229.18 * (
        0.000075
        + 0.001868 * math.cos(gamma)
        - 0.032077 * math.sin(gamma)
        - 0.014615 * math.cos(2.0 * gamma)
        - 0.040849 * math.sin(2.0 * gamma)
    )

    solar_time_min = (utc_hours * 60.0 + eq_time_min + 4.0 * lon) % 1440.0
    hour_angle_deg = (solar_time_min / 4.0) - 180.0
    hour_angle_rad = math.radians(hour_angle_deg)
    lat_rad = math.radians(_clamp(lat, -90.0, 90.0))

    cos_zenith = _clamp(
        math.sin(lat_rad) * math.sin(decl_rad)
        + math.cos(lat_rad) * math.cos(decl_rad) * math.cos(hour_angle_rad),
        -1.0,
        1.0,
    )
    return round(90.0 - math.degrees(math.acos(cos_zenith)), 2)


class WeatherAudioMapper:
    """
    Pure, deterministic mapping layer converting atmospheric telemetry and
    solar/time-of-day context into Spotify audio feature targets and seed genres.
    """

    DEFAULT_FALLBACK_GENRES: tuple[str, ...] = ("indie", "ambient", "pop", "deep-house")

    def __init__(self, fallback_seed_genres: Iterable[str] | None = None) -> None:
        cleaned = tuple(
            g.strip().lower() for g in (fallback_seed_genres or self.DEFAULT_FALLBACK_GENRES) if g.strip()
        )
        self._fallback_genres: tuple[str, ...] = cleaned[:5] or self.DEFAULT_FALLBACK_GENRES

    def map_weather_to_audio(
        self,
        weather: WeatherData,
        now_utc: Optional[datetime] = None,
        gloom_streak_hours: float = 0.0,
        vitamin_d_threshold_hours: float = 48.0,
        vitamin_d_ramp_hours: float = 24.0,
    ) -> AudioTargets:
        dt_utc = now_utc or datetime.now(timezone.utc)
        if dt_utc.tzinfo is None:
            dt_utc = dt_utc.replace(tzinfo=timezone.utc)
        else:
            dt_utc = dt_utc.astimezone(timezone.utc)

        solar_elev = compute_solar_elevation_deg(weather.latitude, weather.longitude, dt_utc)
        local_dt = dt_utc + timedelta(seconds=weather.timezone_offset_sec)
        local_hour = local_dt.hour + (local_dt.minute / 60.0)

        # Smooth daylight factor: 0.0 at <= -12 deg, smooth ramp through twilight, 1.0 at >= +35 deg
        day_t = _clamp((solar_elev - (-12.0)) / (35.0 - (-12.0)))
        daylight_factor = day_t * day_t * (3.0 - 2.0 * day_t)

        # Late-night factor: 1.0 when elevation <= -6 deg and local hour in [22:00, 04:30]
        darkness_weight = _clamp((-solar_elev) / 6.0)
        if local_hour >= 22.0 or local_hour <= 4.5:
            hour_weight = 1.0
        elif 21.0 <= local_hour < 22.0:
            hour_weight = local_hour - 21.0
        elif 4.5 < local_hour <= 5.5:
            hour_weight = 5.5 - local_hour
        else:
            hour_weight = 0.0
        late_night_factor = darkness_weight * hour_weight

        # Twilight / Golden Hour factor: peaks near +3 deg, 0.0 outside [-4 deg, +10 deg]
        twilight_factor = 1.0 - _clamp(abs(solar_elev - 3.0) / 7.0)

        # Normalize core atmospheric drivers to [0.0, 1.0]
        temp_norm = _clamp(weather.temperature_c / 30.0)
        cloud_norm = _clamp(weather.cloud_cover_pct / 100.0)
        clearness_norm = 1.0 - cloud_norm
        precip_norm = _clamp(weather.precipitation_mm_h / 8.0)

        condition = weather.condition_main.lower()
        cid = weather.condition_id

        is_stormy = (
            (200 <= cid < 300)
            or cid in (771, 781)
            or condition == "thunderstorm"
            or weather.wind_speed_mps >= 15.0
        )
        is_rainy = (300 <= cid < 600) or condition in ("rain", "drizzle") or precip_norm > 0.05
        is_snowy = (600 <= cid < 700) or condition == "snow"

        # Neutral baseline
        valence = 0.50
        energy = 0.50
        acousticness = 0.35
        danceability = 0.55
        tempo = 110.0
        instrumentalness = 0.22

        # 1. Clear skies & warm temperatures -> upbeat, danceable, energetic
        valence += (clearness_norm * 0.25) + ((temp_norm - 0.5) * 0.22)
        energy += (clearness_norm * 0.18) + ((temp_norm - 0.5) * 0.16)
        danceability += (clearness_norm * 0.22) + ((temp_norm - 0.4) * 0.18)
        acousticness -= clearness_norm * 0.12
        tempo += (clearness_norm * 10.0) + ((temp_norm - 0.5) * 14.0)

        # 2. High cloud cover -> lowers energy and valence
        valence -= cloud_norm * 0.22
        energy -= cloud_norm * 0.20
        danceability -= cloud_norm * 0.10
        tempo -= cloud_norm * 8.0
        instrumentalness += cloud_norm * 0.08

        # 3. Rain / precipitation -> reflective, ambient, acoustic
        rain_weight = max(precip_norm, 0.35) if (is_rainy or is_snowy) else 0.0
        if is_rainy or is_snowy:
            valence -= 0.22 * rain_weight
            acousticness += 0.40 * rain_weight
            energy -= 0.12 * rain_weight
            danceability -= 0.15 * rain_weight
            tempo -= 14.0 * rain_weight
            instrumentalness += 0.12 * rain_weight

        # 4. Stormy / severe weather -> high energy, low valence
        if is_stormy:
            valence = min(valence, 0.28) - (0.08 * precip_norm)
            energy = max(energy, 0.72) + (0.18 * max(precip_norm, 0.4))
            acousticness = min(acousticness, 0.22)
            danceability = _clamp(danceability + 0.05, 0.35, 0.72)
            tempo = max(tempo, 126.0) + (12.0 * precip_norm)

        # 5. Solar & time-of-day modulation
        # Daytime preservation: keeps steady energy/tempo/danceability and lower instrumentalness
        energy += 0.14 * daylight_factor
        danceability += 0.12 * daylight_factor
        tempo += 10.0 * daylight_factor
        instrumentalness -= 0.10 * daylight_factor

        # Twilight / Golden Hour: slight warmth and acoustic boost
        acousticness += 0.08 * twilight_factor
        valence += 0.05 * twilight_factor

        # Late night: strongly boost instrumentalness, soften energy/tempo
        atmospheric_weight = max(rain_weight, cloud_norm * 0.7)
        instrumentalness += late_night_factor * (0.40 + 0.20 * atmospheric_weight)
        energy -= 0.22 * late_night_factor
        danceability -= 0.12 * late_night_factor
        tempo -= 16.0 * late_night_factor
        acousticness += 0.14 * late_night_factor

        seed_genres, mood_profile = self._select_genres_and_profile(
            is_stormy=is_stormy,
            is_rainy=is_rainy,
            is_snowy=is_snowy,
            cloud_norm=cloud_norm,
            temp_norm=temp_norm,
            daylight_factor=daylight_factor,
            late_night_factor=late_night_factor,
        )

        if is_rainy or is_snowy or is_stormy or weather.cloud_cover_pct >= 65:
            preferred_mode: Optional[int] = 0
            mode_bias_strength = _clamp(
                max(rain_weight, cloud_norm * 0.85, 0.75 if is_stormy else 0.0)
            )
        elif weather.cloud_cover_pct <= 35:
            preferred_mode = 1
            mode_bias_strength = _clamp(
                0.45 + (0.35 * clearness_norm) + (0.20 * max(0.0, temp_norm - 0.3))
            )
        else:
            preferred_mode = None
            mode_bias_strength = 0.0

        # 6. Vitamin D counter-weather uplift for multi-day gloom streaks
        is_current_gloomy = (
            weather.cloud_cover_pct >= 65
            or weather.precipitation_mm_h > 0.0
            or condition in {"rain", "drizzle", "thunderstorm", "snow", "mist", "fog", "haze"}
            or (200 <= cid < 782)
        )
        effective_streak = max(0.0, float(gloom_streak_hours))
        if is_current_gloomy and effective_streak >= vitamin_d_threshold_hours:
            vitamin_d_factor = _clamp(
                (effective_streak - vitamin_d_threshold_hours) / max(vitamin_d_ramp_hours, 1e-6)
            )
        else:
            vitamin_d_factor = 0.0

        if vitamin_d_factor > 0.0:
            night_moderation = 1.0 - (0.30 * late_night_factor)
            valence += 0.36 * vitamin_d_factor * night_moderation
            energy += 0.18 * vitamin_d_factor
            danceability += 0.16 * vitamin_d_factor
            tempo += 12.0 * vitamin_d_factor
            instrumentalness -= 0.14 * vitamin_d_factor * (1.0 - 0.5 * late_night_factor)
            acousticness += (0.45 - acousticness) * (0.70 * vitamin_d_factor)

            if vitamin_d_factor >= 0.4:
                preferred_mode = 1
                mode_bias_strength = _clamp(0.45 + 0.35 * vitamin_d_factor)

            uplift_genres: list[str] = []
            for genre in ("soul", "pop", "indie", *seed_genres):
                if genre not in uplift_genres:
                    uplift_genres.append(genre)
                if len(uplift_genres) == 5:
                    break
            seed_genres = tuple(uplift_genres)
            mood_profile = f"{mood_profile}+vitamin-d"

        return AudioTargets(
            valence=round(_clamp(valence), 3),
            energy=round(_clamp(energy), 3),
            acousticness=round(_clamp(acousticness), 3),
            danceability=round(_clamp(danceability), 3),
            tempo_bpm=round(_clamp(tempo, 60.0, 175.0), 1),
            seed_genres=seed_genres,
            mood_profile=mood_profile,
            instrumentalness=round(_clamp(instrumentalness), 3),
            solar_elevation_deg=solar_elev,
            preferred_mode=preferred_mode,
            mode_bias_strength=round(mode_bias_strength, 3),
            vitamin_d_factor=round(vitamin_d_factor, 3),
            gloom_streak_hours=round(effective_streak, 2),
        )

    def _select_genres_and_profile(
        self,
        *,
        is_stormy: bool,
        is_rainy: bool,
        is_snowy: bool,
        cloud_norm: float,
        temp_norm: float,
        daylight_factor: float,
        late_night_factor: float,
    ) -> tuple[tuple[str, ...], str]:
        is_late_night = late_night_factor >= 0.6

        if is_stormy:
            preferred: tuple[str, ...] = ("electronic", "rock", "deep-house")
            profile = "midnight-storm-intense" if is_late_night else "stormy-intense"
        elif is_rainy:
            preferred = ("ambient", "indie", "acoustic")
            if is_late_night:
                profile = "midnight-rain-ambient"
            elif daylight_factor >= 0.35:
                profile = "rainy-daytime-groove"
            else:
                profile = "rainy-reflective"
        elif is_snowy:
            preferred = ("ambient", "chill", "acoustic")
            profile = "midnight-snow-ambient" if is_late_night else "snowy-serene"
        elif cloud_norm >= 0.70:
            preferred = ("indie", "chill", "ambient")
            profile = "late-night-overcast" if is_late_night else "overcast-mellow"
        elif temp_norm >= 0.60 and cloud_norm <= 0.35:
            preferred = ("pop", "deep-house", "indie")
            profile = "clear-night-chill" if is_late_night else "sunny-midday-upbeat"
        else:
            preferred = ()
            profile = "late-night-ambient" if is_late_night else "balanced-temperate"

        if is_late_night:
            preferred = (*preferred, "ambient", "chill", "study")

        # Blend weather-matched genres with configured fallback genres (Spotify max 5 seeds)
        merged: list[str] = []
        for genre in (*preferred, *self._fallback_genres):
            if genre not in merged:
                merged.append(genre)
            if len(merged) == 5:
                break

        return tuple(merged), profile
