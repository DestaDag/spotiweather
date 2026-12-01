from __future__ import annotations

import argparse
import hmac
import html
import json
import logging
import signal
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlencode, urlparse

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


def _start_http_server(
    port: int,
    engine: WeatherDJEngine | None = None,
    control_token: str | None = None,
) -> tuple[ThreadingHTTPServer, threading.Thread]:
    configured_token = control_token.strip() if control_token else None

    class HealthRequestHandler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, status_code: int, body: str) -> None:
            encoded = body.encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def _request_tokens(self, parsed: Any, include_body: bool) -> list[str]:
            candidates: list[str] = []
            authorization = self.headers.get("Authorization", "")
            scheme, separator, credentials = authorization.partition(" ")
            if separator and scheme.lower() == "bearer" and credentials.strip():
                candidates.append(credentials.strip())

            candidates.extend(parse_qs(parsed.query).get("token", []))
            if include_body:
                content_type = self.headers.get("Content-Type", "").split(";", 1)[0].strip()
                content_length = self.headers.get("Content-Length", "0")
                try:
                    body_length = int(content_length)
                except ValueError:
                    body_length = 0
                if (
                    content_type == "application/x-www-form-urlencoded"
                    and 0 < body_length <= 8192
                ):
                    try:
                        body = self.rfile.read(body_length).decode("utf-8")
                    except UnicodeDecodeError:
                        body = ""
                    candidates.extend(parse_qs(body).get("token", []))
            return candidates

        def _authorize(self, parsed: Any, include_body: bool = False) -> bool:
            if not configured_token:
                self._send_json(
                    403,
                    {
                        "error": (
                            "Control endpoints are disabled because CONTROL_TOKEN "
                            "is not configured."
                        )
                    },
                )
                return False

            expected = configured_token.encode("utf-8")
            valid = any(
                hmac.compare_digest(candidate.encode("utf-8"), expected)
                for candidate in self._request_tokens(parsed, include_body)
            )
            if not valid:
                self.send_response(401)
                self.send_header("WWW-Authenticate", "Bearer")
                body = json.dumps({"error": "Missing or invalid control token."}).encode(
                    "utf-8"
                )
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return False
            return True

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in {"/", "/health"}:
                self._send_json(200, {"status": "ok", "service": "spotiweather"})
                return

            if parsed.path not in {"/control", "/status", "/pause", "/resume"}:
                self.send_error(404)
                return

            if not self._authorize(parsed):
                return
            if parsed.path == "/status":
                if engine is None:
                    self._send_json(503, {"error": "Control engine is unavailable."})
                else:
                    self._send_json(200, engine.get_status_snapshot())
                return
            if parsed.path == "/control":
                if engine is None:
                    self._send_json(503, {"error": "Control engine is unavailable."})
                    return
                snapshot = engine.get_status_snapshot()
                paused = bool(snapshot.get("paused"))
                status = "PAUSED" if paused else "ACTIVE"
                weather = snapshot.get("latest_weather") or {}
                weather_description = "No weather data yet."
                if weather:
                    weather_description = (
                        f"{weather.get('location', 'Unknown location')}: "
                        f"{weather.get('condition', 'Unknown conditions')}, "
                        f"{weather.get('temperature_c', 'N/A')}°C"
                    )
                profile = snapshot.get("latest_profile") or "Not available"
                token_value = html.escape(configured_token or "", quote=True)
                page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Spotiweather Control</title>
<style>
body {{ margin: 0; padding: 2rem 1rem; background: #10131a; color: #f4f6fb;
  font: 1.1rem system-ui, sans-serif; }}
main {{ max-width: 32rem; margin: auto; }}
h1 {{ font-size: 1.8rem; }}
.state {{ color: {'#ffcc66' if paused else '#7de2a8'}; font-weight: 800; }}
.details {{ color: #c4cada; line-height: 1.6; }}
form {{ margin: 1rem 0; }}
button {{ width: 100%; min-height: 4.5rem; border: 0; border-radius: .75rem;
  background: #4b7bec; color: white; font-size: 1.3rem; font-weight: 700; }}
form:last-of-type button {{ background: #20a36a; }}
</style>
</head>
<body><main>
<h1>Spotiweather</h1>
<p class="state">{status}</p>
<p class="details">Latest weather: {html.escape(str(weather_description))}<br>
Latest profile: {html.escape(str(profile))}</p>
<form method="POST" action="/pause">
<input type="hidden" name="token" value="{token_value}">
<button type="submit">Pause</button></form>
<form method="POST" action="/resume">
<input type="hidden" name="token" value="{token_value}">
<button type="submit">Resume</button></form>
</main></body></html>"""
                self._send_html(200, page)
                return
            self.send_error(405)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path not in {"/control", "/status", "/pause", "/resume"}:
                self.send_error(404)
                return
            if not self._authorize(parsed, include_body=True):
                return
            if parsed.path not in {"/pause", "/resume"}:
                self.send_error(405)
                return
            if engine is None:
                self._send_json(503, {"error": "Control engine is unavailable."})
                return

            paused = parsed.path == "/pause"
            engine.set_paused(paused)
            if "application/json" not in self.headers.get("Accept", "").lower():
                location = f"/control?{urlencode({'token': configured_token or ''})}"
                self.send_response(303)
                self.send_header("Location", location)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self._send_json(200, engine.get_status_snapshot())

        def log_message(self, _format: str, *_args: Any) -> None:
            return

    server = ThreadingHTTPServer(("0.0.0.0", port), HealthRequestHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def _stop_http_server(
    server: ThreadingHTTPServer, thread: threading.Thread
) -> None:
    server.shutdown()
    server.server_close()
    thread.join()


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
    parser.add_argument(
        "--http-port",
        type=int,
        default=None,
        help="Start a health server on this port (overrides PORT).",
    )
    parser.add_argument(
        "--print-refresh-token",
        action="store_true",
        help="Print the Spotify refresh token from the OAuth cache and exit.",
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

    if args.print_refresh_token:
        spotify_client = SpotifyPlaybackClient(
            client_id=config.spotify_client_id,
            client_secret=config.spotify_client_secret,
            redirect_uri=config.spotify_redirect_uri,
            cache_path=config.spotify_cache_path,
            open_browser=config.spotify_open_browser,
            refresh_token=config.spotify_refresh_token,
        )
        refresh_token = spotify_client.export_refresh_token()
        if not refresh_token:
            print("No Spotify refresh token is available.", file=sys.stderr)
            return 1
        print(refresh_token)
        return 0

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
        open_browser=config.spotify_open_browser,
        refresh_token=config.spotify_refresh_token,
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

    http_server = None
    http_thread = None
    http_port = args.http_port if args.http_port is not None else config.http_port
    try:
        if http_port is not None:
            http_server, http_thread = _start_http_server(
                http_port,
                engine=engine,
                control_token=config.control_token,
            )
            logger.info("Health server listening on port %d.", http_server.server_address[1])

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
        if http_server is not None and http_thread is not None:
            _stop_http_server(http_server, http_thread)
        weather_client.close()
        library_db.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())