from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from weather_dj.weather_client import WeatherData


@dataclass(frozen=True, slots=True)
class AudioTargets:
    valence: float        # 0.0 (sad/dark) -> 1.0 (happy/euphoric)
    energy: float         # 0.0 (calm)     -> 1.0 (intense)
    acousticness: float   # 0.0 (electric) -> 1.0 (acoustic)
    danceability: float   # 0.0 (ambient)  -> 1.0 (groovy)
    tempo_bpm: float      # Beats per minute
    seed_genres: tuple[str, ...]
    mood_profile: str


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


class WeatherAudioMapper:
    """
    Pure, deterministic mapping layer converting atmospheric telemetry
    into Spotify audio feature targets and seed genres.
    """

    DEFAULT_FALLBACK_GENRES: tuple[str, ...] = ("indie", "ambient", "pop", "deep-house")

    def __init__(self, fallback_seed_genres: Iterable[str] | None = None) -> None:
        cleaned = tuple(
            g.strip().lower() for g in (fallback_seed_genres or self.DEFAULT_FALLBACK_GENRES) if g.strip()
        )
        self._fallback_genres: tuple[str, ...] = cleaned[:5] or self.DEFAULT_FALLBACK_GENRES

    def map_weather_to_audio(self, weather: WeatherData) -> AudioTargets:
        # Normalize core atmospheric drivers to [0.0, 1.0]
        # 0°C -> 0.0, 30°C -> 1.0
        temp_norm = _clamp(weather.temperature_c / 30.0)
        cloud_norm = _clamp(weather.cloud_cover_pct / 100.0)
        clearness_norm = 1.0 - cloud_norm
        # 0 mm/h -> 0.0, >= 8 mm/h -> 1.0
        precip_norm = _clamp(weather.precipitation_mm_h / 8.0)

        condition = weather.condition_main.lower()
        cid = weather.condition_id

        # Severe / stormy detection: OWM Thunderstorm (2xx), Squall (771), Tornado (781), or gale winds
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

        # 3. Rain / precipitation -> reflective, ambient, acoustic
        if is_rainy or is_snowy:
            rain_weight = max(precip_norm, 0.35)
            valence -= 0.22 * rain_weight
            acousticness += 0.40 * rain_weight
            energy -= 0.12 * rain_weight
            danceability -= 0.15 * rain_weight
            tempo -= 14.0 * rain_weight

        # 4. Stormy / severe weather -> high energy, low valence
        if is_stormy:
            valence = min(valence, 0.28) - (0.08 * precip_norm)
            energy = max(energy, 0.72) + (0.18 * max(precip_norm, 0.4))
            acousticness = min(acousticness, 0.22)
            danceability = _clamp(danceability + 0.05, 0.35, 0.72)
            tempo = max(tempo, 126.0) + (12.0 * precip_norm)

        seed_genres, mood_profile = self._select_genres_and_profile(
            is_stormy=is_stormy,
            is_rainy=is_rainy,
            is_snowy=is_snowy,
            cloud_norm=cloud_norm,
            temp_norm=temp_norm,
        )

        return AudioTargets(
            valence=round(_clamp(valence), 3),
            energy=round(_clamp(energy), 3),
            acousticness=round(_clamp(acousticness), 3),
            danceability=round(_clamp(danceability), 3),
            tempo_bpm=round(_clamp(tempo, 60.0, 175.0), 1),
            seed_genres=seed_genres,
            mood_profile=mood_profile,
        )

    def _select_genres_and_profile(
        self,
        *,
        is_stormy: bool,
        is_rainy: bool,
        is_snowy: bool,
        cloud_norm: float,
        temp_norm: float,
    ) -> tuple[tuple[str, ...], str]:
        if is_stormy:
            preferred = ("electronic", "rock", "deep-house")
            profile = "stormy-intense"
        elif is_rainy:
            preferred = ("ambient", "indie", "acoustic")
            profile = "rainy-reflective"
        elif is_snowy:
            preferred = ("ambient", "chill", "acoustic")
            profile = "snowy-serene"
        elif cloud_norm >= 0.70:
            preferred = ("indie", "chill", "ambient")
            profile = "overcast-mellow"
        elif temp_norm >= 0.60 and cloud_norm <= 0.35:
            preferred = ("pop", "deep-house", "indie")
            profile = "sunny-upbeat"
        else:
            preferred = ()
            profile = "balanced-temperate"

        # Blend weather-matched genres with configured fallback genres (Spotify max 5 seeds)
        merged: list[str] = []
        for genre in (*preferred, *self._fallback_genres):
            if genre not in merged:
                merged.append(genre)
            if len(merged) == 5:
                break

        return tuple(merged), profile