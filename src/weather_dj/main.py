from __future__ import annotations

import argparse
import logging
import signal
import sys
from pathlib import Path
from typing import Any

import numpy as np

from weather_dj.config import AppConfig, ConfigurationError
from weather_dj.engine import WeatherDJEngine
from weather_dj.library_db import LibraryCacheDB
from weather_dj.logging_setup import configure_logging
from weather_dj.mapper import WeatherAudioMapper
from weather_dj.spotify_client import SpotifyPlaybackClient
from weather_dj.vector_scorer import VectorScorer
from weather_dj.weather_client import WeatherClient

logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Continuously manage live Spotify playback based on local weather."
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="Optional path to a .env file.",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run a single inspection/queue cycle and exit.",
    )
    parser.add_argument(
        "--sync-library",
        action="store_true",
        help="Force-refresh SPOTIFY_SOURCE_PLAYLIST_ID into the local SQLite cache and exit.",
    )
    parser.add_argument(
        "--islands",
        action="store_true",
        help="Inspect Sonic Islands in the cached source library and exit.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    try:
        config = AppConfig.from_env(env_file=args.env_file)
    except ConfigurationError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    configure_logging(level=config.log_level, fmt=config.log_format)

    library_db = LibraryCacheDB(db_path=config.library_db_path)
    if args.islands:
        try:
            if not config.spotify_source_playlist_id:
                logger.error("SPOTIFY_SOURCE_PLAYLIST_ID is not configured; cannot inspect islands.")
                return 2
            cached_rows = library_db.get_tracks_for_source(config.spotify_source_playlist_id)
            if not cached_rows:
                print(f"No cached tracks found for '{config.spotify_source_playlist_id}'.")
                return 0
            matrix = np.stack(
                [
                    VectorScorer.build_audio_vector(track, features)
                    for track, features in cached_rows
                ]
            )
            library_z, _, _ = VectorScorer.standardize_library(matrix)
            model = VectorScorer.fit_sonic_islands(
                library_z, config.sonic_islands_count, max_iter=50, seed=42
            )
            if model is None:
                print(f"Sonic Islands require at least 8 cached tracks; found {len(cached_rows)}.")
                return 0
            print(f"Sonic Islands for '{config.spotify_source_playlist_id}' ({len(cached_rows)} tracks):")
            for island_index, island_name in enumerate(model.island_names):
                members = [
                    cached_rows[index][0].display_name
                    for index, label in enumerate(model.labels)
                    if int(label) == island_index
                ]
                samples = ", ".join(members[:3]) or "(no tracks)"
                print(f"- {island_name}: {len(members)} tracks — {samples}")
            return 0
        finally:
            library_db.close()

    weather_client = WeatherClient(
        api_key=config.owm_api_key,
        city=config.owm_city,
        lat=config.owm_lat,
        lon=config.owm_lon,
        units=config.owm_units,
        cache_ttl_seconds=config.weather_cache_ttl_seconds,
    )
    mapper = WeatherAudioMapper(fallback_seed_genres=config.fallback_seed_genres)
    spotify_client = SpotifyPlaybackClient(
        client_id=config.spotify_client_id,
        client_secret=config.spotify_client_secret,
        redirect_uri=config.spotify_redirect_uri,
        cache_path=config.spotify_cache_path,
        library_db=library_db,
        library_sync_ttl_seconds=config.library_sync_ttl_seconds,
        feedback_weight=config.feedback_weight,
        skip_cooldown_hours=config.skip_cooldown_hours,
        library_zscore_blend=config.library_zscore_blend,
        sonic_islands_count=config.sonic_islands_count,
        sonic_island_bonus=config.sonic_island_bonus,
        skip_audio_sigma=config.skip_audio_sigma,
        skip_weather_sigma=config.skip_weather_sigma,
        skip_decay_half_life_hours=config.skip_decay_half_life_hours,
        live_steering_strength=config.live_steering_strength,
        live_steering_ttl_seconds=config.live_steering_ttl_seconds,
    )
    engine = WeatherDJEngine(
        config=config,
        weather_client=weather_client,
        mapper=mapper,
        spotify_client=spotify_client,
        library_db=library_db,
    )

    def _handle_shutdown(signum: int, _frame: Any) -> None:
        logger.info("Received OS signal %d.", signum)
        engine.stop()

    signal.signal(signal.SIGINT, _handle_shutdown)
    signal.signal(signal.SIGTERM, _handle_shutdown)

    try:
        if args.sync_library:
            if not config.spotify_source_playlist_id:
                logger.error("SPOTIFY_SOURCE_PLAYLIST_ID is not configured; cannot sync library.")
                return 2
            count = spotify_client.sync_source_library(config.spotify_source_playlist_id)
            logger.info(
                "Synced %d tracks from '%s' into local library cache (%s).",
                count,
                config.spotify_source_playlist_id,
                config.library_db_path,
            )
        elif args.once:
            engine.run_cycle()
        else:
            engine.run_forever()
    finally:
        weather_client.close()
        library_db.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())