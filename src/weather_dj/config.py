from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import find_dotenv, load_dotenv


class ConfigurationError(ValueError):
    """Raised when required environment configuration is missing or invalid."""


def _require_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise ConfigurationError(f"Missing required environment variable: {name}")
    return value


def _optional_float(name: str) -> Optional[float]:
    raw = os.getenv(name, "").strip()
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigurationError(f"Environment variable {name} must be a float, got {raw!r}") from exc


def _optional_int(name: str, minimum: int, maximum: int) -> Optional[int]:
    raw = os.getenv(name, "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigurationError(f"Environment variable {name} must be an integer, got {raw!r}") from exc
    if value < minimum or value > maximum:
        raise ConfigurationError(
            f"Environment variable {name} must be between {minimum} and {maximum}, got {value}"
        )
    return value


def _int_env(name: str, default: int, minimum: int = 1) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigurationError(f"Environment variable {name} must be an integer, got {raw!r}") from exc
    if value < minimum:
        raise ConfigurationError(f"Environment variable {name} must be >= {minimum}, got {value}")
    return value


def _float_env(name: str, default: float, minimum: float = 0.0) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ConfigurationError(f"Environment variable {name} must be a float, got {raw!r}") from exc
    if value < minimum:
        raise ConfigurationError(f"Environment variable {name} must be >= {minimum}, got {value}")
    return value


def _bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    raise ConfigurationError(
        f"Environment variable {name} must be a boolean (true/false), got {raw!r}"
    )


@dataclass(frozen=True, slots=True)
class AppConfig:
    # OpenWeatherMap
    owm_api_key: str
    owm_city: Optional[str]
    owm_lat: Optional[float]
    owm_lon: Optional[float]
    owm_units: str
    owm_max_daily_requests: int
    owm_cache_path: str

    # Spotify
    spotify_client_id: str
    spotify_client_secret: str
    spotify_redirect_uri: str
    spotify_cache_path: str
    spotify_source_playlist_id: Optional[str]

    # Mapper & Engine
    fallback_seed_genres: tuple[str, ...]
    poll_interval_seconds: int
    min_queue_threshold: int
    tracks_to_enqueue: int
    weather_cache_ttl_seconds: int
    recent_history_limit: int
    queue_mode: str

    # Library Cache & Feedback Learning
    library_db_path: str
    library_sync_ttl_seconds: int
    skip_threshold_seconds: int
    feedback_weight: float
    skip_cooldown_hours: int

    # Logging
    log_level: str
    log_format: str

    # Spatial Skip Learning
    skip_monitor_enabled: bool = True
    skip_poll_interval_seconds: float = 4.0
    skip_completion_threshold: float = 0.35
    skip_audio_sigma: float = 0.22
    skip_weather_sigma: float = 0.35
    skip_initial_weight: float = 0.55
    skip_decay_half_life_hours: float = 72.0
    resonance_completion_threshold: float = 0.85
    resonance_initial_weight: float = 0.35
    manual_override_weight: float = 0.75
    live_steering_strength: float = 0.30
    live_steering_ttl_seconds: int = 1800
    library_zscore_blend: float = 0.60
    sonic_islands_count: int = 6
    sonic_island_bonus: float = 0.10

    # Vitamin D Counter-Weather Mode
    vitamin_d_enabled: bool = True
    vitamin_d_threshold_hours: float = 48.0
    vitamin_d_ramp_hours: float = 24.0
    vitamin_d_max_gap_hours: float = 36.0
    current_track_steering_weight: float = 0.20
    manual_queue_steering_weight: float = 0.45
    manual_queue_resonance_weight: float = 0.70
    context_follow_enabled: bool = True
    context_harvest_enabled: bool = False
    context_playlist_ratio: float = 0.70
    context_vibe_steering_weight: float = 0.35
    spotify_refresh_token: Optional[str] = None
    spotify_open_browser: bool = True
    http_port: Optional[int] = None
    control_token: Optional[str] = None

    @classmethod
    def from_env(cls, env_file: Optional[Path] = None) -> "AppConfig":
        if env_file is not None:
            if not env_file.is_file():
                raise ConfigurationError(f"Specified env file not found: {env_file}")
            load_dotenv(dotenv_path=env_file, override=False)
        else:
            discovered = find_dotenv(filename=".env", usecwd=True)
            if discovered:
                load_dotenv(dotenv_path=discovered, override=False)
            else:
                project_env = Path(__file__).resolve().parents[2] / ".env"
                if project_env.is_file():
                    load_dotenv(dotenv_path=project_env, override=False)

        owm_city = os.getenv("OWM_CITY", "").strip() or None
        owm_lat = _optional_float("OWM_LAT")
        owm_lon = _optional_float("OWM_LON")

        if owm_city is None and (owm_lat is None or owm_lon is None):
            raise ConfigurationError(
                "Weather location requires either OWM_CITY or both OWM_LAT and OWM_LON."
            )

        raw_genres = os.getenv("FALLBACK_SEED_GENRES", "indie,ambient,pop,deep-house")
        genres = tuple(g.strip().lower() for g in raw_genres.split(",") if g.strip())
        if not genres:
            genres = ("indie", "ambient", "pop", "deep-house")

        log_format = os.getenv("LOG_FORMAT", "text").strip().lower()
        if log_format not in {"text", "json"}:
            raise ConfigurationError("LOG_FORMAT must be 'text' or 'json'.")

        queue_mode = os.getenv("QUEUE_MODE", "managed").strip().lower()
        if queue_mode not in {"managed", "total"}:
            raise ConfigurationError("QUEUE_MODE must be 'managed' or 'total'.")

        source_playlist = os.getenv("SPOTIFY_SOURCE_PLAYLIST_ID", "").strip() or None
        refresh_token = os.getenv("SPOTIFY_REFRESH_TOKEN", "").strip() or None
        control_token = os.getenv("CONTROL_TOKEN", "").strip() or None
        http_port = _optional_int("PORT", minimum=0, maximum=65535)

        resonance_completion_threshold = _float_env(
            "RESONANCE_COMPLETION_THRESHOLD", 0.85, minimum=0.50
        )
        if (
            not math.isfinite(resonance_completion_threshold)
            or resonance_completion_threshold <= 0.50
            or resonance_completion_threshold >= 0.99
        ):
            raise ConfigurationError("RESONANCE_COMPLETION_THRESHOLD must be > 0.50 and < 0.99")
        resonance_initial_weight = _float_env(
            "RESONANCE_INITIAL_WEIGHT", 0.35, minimum=0.0
        )
        manual_override_weight = _float_env("MANUAL_OVERRIDE_WEIGHT", 0.75, minimum=0.0)
        live_steering_strength = _float_env(
            "LIVE_STEERING_STRENGTH", 0.30, minimum=0.0
        )
        if not math.isfinite(live_steering_strength) or live_steering_strength > 0.85:
            raise ConfigurationError("LIVE_STEERING_STRENGTH must be <= 0.85")
        library_zscore_blend = _float_env("LIBRARY_ZSCORE_BLEND", 0.60, minimum=0.0)
        if not math.isfinite(library_zscore_blend) or library_zscore_blend > 1.0:
            raise ConfigurationError("LIBRARY_ZSCORE_BLEND must be <= 1.0")
        sonic_islands_count = _int_env("SONIC_ISLANDS_COUNT", 6, minimum=2)
        if sonic_islands_count > 12:
            raise ConfigurationError("SONIC_ISLANDS_COUNT must be <= 12")
        sonic_island_bonus = _float_env("SONIC_ISLAND_BONUS", 0.10, minimum=0.0)
        if not math.isfinite(sonic_island_bonus) or sonic_island_bonus > 0.5:
            raise ConfigurationError("SONIC_ISLAND_BONUS must be <= 0.5")
        if not math.isfinite(resonance_initial_weight):
            raise ConfigurationError("RESONANCE_INITIAL_WEIGHT must be finite")
        if not math.isfinite(manual_override_weight):
            raise ConfigurationError("MANUAL_OVERRIDE_WEIGHT must be finite")
        current_track_steering_weight = _float_env(
            "CURRENT_TRACK_STEERING_WEIGHT", 0.20, minimum=0.0
        )
        if (
            not math.isfinite(current_track_steering_weight)
            or current_track_steering_weight > 0.70
        ):
            raise ConfigurationError("CURRENT_TRACK_STEERING_WEIGHT must be <= 0.70")
        manual_queue_steering_weight = _float_env(
            "MANUAL_QUEUE_STEERING_WEIGHT", 0.45, minimum=0.0
        )
        if (
            not math.isfinite(manual_queue_steering_weight)
            or manual_queue_steering_weight > 0.85
        ):
            raise ConfigurationError("MANUAL_QUEUE_STEERING_WEIGHT must be <= 0.85")
        manual_queue_resonance_weight = _float_env(
            "MANUAL_QUEUE_RESONANCE_WEIGHT", 0.70, minimum=0.0
        )
        if not math.isfinite(manual_queue_resonance_weight):
            raise ConfigurationError("MANUAL_QUEUE_RESONANCE_WEIGHT must be finite")
        context_playlist_ratio = _float_env("CONTEXT_PLAYLIST_RATIO", 0.70, minimum=0.0)
        if not math.isfinite(context_playlist_ratio) or context_playlist_ratio > 1.0:
            raise ConfigurationError("CONTEXT_PLAYLIST_RATIO must be <= 1.0")
        context_vibe_steering_weight = _float_env(
            "CONTEXT_VIBE_STEERING_WEIGHT", 0.35, minimum=0.0
        )
        if (
            not math.isfinite(context_vibe_steering_weight)
            or context_vibe_steering_weight > 0.80
        ):
            raise ConfigurationError("CONTEXT_VIBE_STEERING_WEIGHT must be <= 0.80")
        
        return cls(
            owm_api_key=_require_env("OWM_API_KEY"),
            owm_city=owm_city,
            owm_lat=owm_lat,
            owm_lon=owm_lon,
            owm_units=os.getenv("OWM_UNITS", "metric").strip() or "metric",
            owm_max_daily_requests=_int_env("OWM_MAX_DAILY_REQUESTS", 1000, minimum=1),
            owm_cache_path=os.getenv("OWM_CACHE_PATH", ".weather_cache.json").strip(),
            spotify_client_id=_require_env("SPOTIFY_CLIENT_ID"),
            spotify_client_secret=_require_env("SPOTIFY_CLIENT_SECRET"),
            spotify_redirect_uri=_require_env("SPOTIFY_REDIRECT_URI"),
            spotify_cache_path=os.getenv("SPOTIFY_CACHE_PATH", ".spotify_token_cache").strip(),
            spotify_refresh_token=refresh_token,
            spotify_open_browser=_bool_env(
                "SPOTIFY_OPEN_BROWSER", default="PORT" not in os.environ
            ),
            http_port=http_port,
            control_token=control_token,
            #spotify_source_playlist_id=os.getenv("SPOTIFY_SOURCE_PLAYLIST_ID"),
            spotify_source_playlist_id=source_playlist,
            fallback_seed_genres=genres[:5],
            queue_mode=queue_mode,
            #fallback_seed_genres=genres[:5],
            poll_interval_seconds=_int_env("POLL_INTERVAL_SECONDS", 15, minimum=3),
            min_queue_threshold=_int_env("MIN_QUEUE_THRESHOLD", 2, minimum=1),
            tracks_to_enqueue=_int_env("TRACKS_TO_ENQUEUE", 3, minimum=1),
            weather_cache_ttl_seconds=_int_env("WEATHER_CACHE_TTL_SECONDS", 300, minimum=10),
            recent_history_limit=_int_env("RECENT_HISTORY_LIMIT", 50, minimum=5),
            library_db_path=os.getenv("LIBRARY_DB_PATH", ".library_cache.sqlite3").strip() or ".library_cache.sqlite3",
            library_sync_ttl_seconds=_int_env("LIBRARY_SYNC_TTL_SECONDS", 21600, minimum=60),
            skip_threshold_seconds=_int_env("SKIP_THRESHOLD_SECONDS", 20, minimum=5),
            feedback_weight=_float_env("FEEDBACK_WEIGHT", 0.45, minimum=0.0),
            skip_cooldown_hours=_int_env("SKIP_COOLDOWN_HOURS", 24, minimum=0),
            log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper(),
            log_format=log_format,
            skip_monitor_enabled=_bool_env("SKIP_MONITOR_ENABLED", True),
            skip_poll_interval_seconds=_float_env("SKIP_POLL_INTERVAL_SECONDS", 4.0, minimum=2.0),
            skip_completion_threshold=_float_env("SKIP_COMPLETION_THRESHOLD", 0.35, minimum=0.05), # capped in validator if needed
            skip_audio_sigma=_float_env("SKIP_AUDIO_SIGMA", 0.22, minimum=0.01),
            skip_weather_sigma=_float_env("SKIP_WEATHER_SIGMA", 0.35, minimum=0.01),
            skip_initial_weight=_float_env("SKIP_INITIAL_WEIGHT", 0.55, minimum=0.0),
            skip_decay_half_life_hours=_float_env("SKIP_DECAY_HALF_LIFE_HOURS", 72.0, minimum=1.0),
            resonance_completion_threshold=resonance_completion_threshold,
            resonance_initial_weight=resonance_initial_weight,
            manual_override_weight=manual_override_weight,
            live_steering_strength=live_steering_strength,
            live_steering_ttl_seconds=_int_env("LIVE_STEERING_TTL_SECONDS", 1800, minimum=60),
            library_zscore_blend=library_zscore_blend,
            sonic_islands_count=sonic_islands_count,
            sonic_island_bonus=sonic_island_bonus,
            vitamin_d_enabled=_bool_env("VITAMIN_D_ENABLED", True),
            vitamin_d_threshold_hours=_float_env("VITAMIN_D_THRESHOLD_HOURS", 48.0, minimum=1.0),
            vitamin_d_ramp_hours=_float_env("VITAMIN_D_RAMP_HOURS", 24.0, minimum=1.0),
            vitamin_d_max_gap_hours=_float_env("VITAMIN_D_MAX_GAP_HOURS", 36.0, minimum=0.0),
            current_track_steering_weight=current_track_steering_weight,
            manual_queue_steering_weight=manual_queue_steering_weight,
            manual_queue_resonance_weight=manual_queue_resonance_weight,
            context_follow_enabled=_bool_env("CONTEXT_FOLLOW_ENABLED", True),
            context_harvest_enabled=_bool_env("CONTEXT_HARVEST_ENABLED", False),
            context_playlist_ratio=context_playlist_ratio,
            context_vibe_steering_weight=context_vibe_steering_weight,
        )