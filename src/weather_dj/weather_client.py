from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Optional

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logger = logging.getLogger(__name__)


class WeatherServiceError(RuntimeError):
    """Raised when OpenWeatherMap data cannot be retrieved or parsed."""


@dataclass(frozen=True, slots=True)
class WeatherData:
    location_name: str
    country: str
    temperature_c: float
    feels_like_c: float
    precipitation_mm_h: float
    cloud_cover_pct: int
    condition_main: str
    condition_description: str
    condition_id: int
    wind_speed_mps: float
    humidity_pct: int
    observed_at: datetime
    latitude: float = 0.0
    longitude: float = 0.0
    timezone_offset_sec: int = 0
    sunrise_utc: Optional[datetime] = None
    sunset_utc: Optional[datetime] = None


class WeatherClient:
    """OpenWeatherMap REST API client with session pooling, retries, and TTL caching."""

    BASE_URL = "https://api.openweathermap.org/data/2.5/weather"

    def __init__(
        self,
        api_key: str,
        city: Optional[str] = None,
        lat: Optional[float] = None,
        lon: Optional[float] = None,
        units: str = "metric",
        cache_ttl_seconds: int = 300,
        max_daily_requests: int = 980,
        cache_path: str = ".weather_cache.json",
        timeout_seconds: float = 10.0,
    ) -> None:
        if not city and (lat is None or lon is None):
            raise ValueError("Provide either 'city' or both 'lat' and 'lon'.")

        self._api_key = api_key
        self._city = city
        self._lat = lat
        self._lon = lon
        self._units = units
        self._cache_ttl = cache_ttl_seconds
        self._max_daily_requests = max_daily_requests
        self._cache_path = cache_path
        self._timeout = timeout_seconds

        self._cached_weather: Optional[WeatherData] = None
        self._cached_at_monotonic: float = 0.0

        self._session = requests.Session()
        retry_strategy = Retry(
            total=3,
            backoff_factor=1.0,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("GET",),
            respect_retry_after_header=True,
        )
        adapter = HTTPAdapter(max_retries=retry_strategy)
        self._session.mount("https://", adapter)

    def get_current_weather(self, force_refresh: bool = False) -> WeatherData:
        now = time.monotonic()
        if (
            not force_refresh
            and self._cached_weather is not None
            and (now - self._cached_at_monotonic) < self._cache_ttl
        ):
            return self._cached_weather

        params: dict[str, Any] = {
            "appid": self._api_key,
            "units": self._units,
        }
        if self._lat is not None and self._lon is not None:
            params["lat"] = self._lat
            params["lon"] = self._lon
        elif self._city:
            params["q"] = self._city

        try:
            response = self._session.get(self.BASE_URL, params=params, timeout=self._timeout)
            response.raise_for_status()
            payload = response.json()
        except requests.RequestException as exc:
            raise WeatherServiceError(f"Failed to query OpenWeatherMap API: {exc}") from exc
        except ValueError as exc:
            raise WeatherServiceError("Invalid JSON received from OpenWeatherMap API.") from exc

        weather = self._parse_payload(payload)
        self._cached_weather = weather
        self._cached_at_monotonic = now

        logger.info(
            "Fetched weather: location=%s, temp=%.1fC, precip=%.2fmm/h, clouds=%d%%, condition=%s",
            weather.location_name,
            weather.temperature_c,
            weather.precipitation_mm_h,
            weather.cloud_cover_pct,
            weather.condition_main,
        )
        return weather

    def _parse_payload(self, payload: dict[str, Any]) -> WeatherData:
        try:
            main_block = payload["main"]
            weather_list = payload["weather"]
            primary_weather = weather_list[0]
            clouds_block = payload.get("clouds", {})
            wind_block = payload.get("wind", {})
            sys_block = payload.get("sys", {})
            coord_block = payload.get("coord", {})
        except (KeyError, IndexError, TypeError) as exc:
            raise WeatherServiceError(f"Unexpected OpenWeatherMap payload structure: {exc}") from exc

        precipitation = 0.0
        for key in ("rain", "snow"):
            precip_block = payload.get(key)
            if isinstance(precip_block, dict):
                if "1h" in precip_block:
                    precipitation += float(precip_block["1h"])
                elif "3h" in precip_block:
                    precipitation += float(precip_block["3h"]) / 3.0

        lat_val = coord_block.get("lat")
        lon_val = coord_block.get("lon")
        latitude = float(lat_val) if lat_val is not None else float(self._lat if self._lat is not None else 0.0)
        longitude = float(lon_val) if lon_val is not None else float(self._lon if self._lon is not None else 0.0)
        tz_offset = int(payload.get("timezone") or 0)

        sunrise_raw = sys_block.get("sunrise")
        sunset_raw = sys_block.get("sunset")
        sunrise_utc = (
            datetime.fromtimestamp(int(sunrise_raw), tz=timezone.utc)
            if sunrise_raw is not None
            else None
        )
        sunset_utc = (
            datetime.fromtimestamp(int(sunset_raw), tz=timezone.utc)
            if sunset_raw is not None
            else None
        )

        return WeatherData(
            location_name=str(payload.get("name") or "Unknown"),
            country=str(sys_block.get("country") or ""),
            temperature_c=float(main_block["temp"]),
            feels_like_c=float(main_block.get("feels_like", main_block["temp"])),
            precipitation_mm_h=round(precipitation, 3),
            cloud_cover_pct=int(clouds_block.get("all", 0)),
            condition_main=str(primary_weather.get("main", "Unknown")),
            condition_description=str(primary_weather.get("description", "")),
            condition_id=int(primary_weather.get("id", 800)),
            wind_speed_mps=float(wind_block.get("speed", 0.0)),
            humidity_pct=int(main_block.get("humidity", 0)),
            observed_at=datetime.now(timezone.utc),
            latitude=latitude,
            longitude=longitude,
            timezone_offset_sec=tz_offset,
            sunrise_utc=sunrise_utc,
            sunset_utc=sunset_utc,
        )

    def close(self) -> None:
        self._session.close()